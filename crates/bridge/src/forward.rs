//! Config-driven alias→target forwarding.
//!
//! Tuta has no server-side forwarding (inbox rules are evaluated by clients
//! and only file into folders), so the bridge re-sends inbound alias mail
//! itself: a sweeper watches the [`MailStore`], and every new mail addressed
//! to a configured alias is re-sent to that alias's target — From = the
//! alias, Reply-To = the original sender, body and attachments verbatim
//! (rebuilt from the cached `.eml` via [`parse_rfc2822`]).
//!
//! Safety model, in the order the guards run:
//! * only mail received after the mapping was first configured (activation
//!   timestamp in `store_meta`) — nothing retroactive, ever;
//! * a max-age window on top, so a bridge that was down for weeks doesn't
//!   burst-send its backlog when it catches up;
//! * never mail sent by one of the account's own addresses (bounce-loop
//!   guard — our own forwards go out as the alias);
//! * persistent per-`(mail, alias)` dedup in the `forwarded` table, written
//!   BEFORE the send, so restarts and re-syncs can never double-send;
//! * a per-alias rate limit as the backstop against external loops the
//!   other guards can't see.
//!
//! Failed sends are retried inline (see [`crate::sync::retry`]) and then
//! recorded as `failed` — never retried across sweeps, never silently
//! dropped from the log.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use log::{debug, error, info, warn};
use tokio::sync::watch;
use tutasdk::folder_system::MailSetKind;

use crate::mail::{parse_rfc2822, ParsedMessage};
use crate::store::LocalStore;
use crate::sync::MailStore;
use crate::tuta::MailBackend;

/// Mail older than this is never forwarded, whatever else says yes.
const MAX_FORWARD_AGE: Duration = Duration::from_secs(7 * 24 * 3600);
/// Backstop against external forwarding loops: after this many sends for one
/// alias inside [`RATE_WINDOW`], further matches are skipped (and re-checked
/// next sweep, so the limit throttles rather than drops).
const RATE_LIMIT_PER_ALIAS: usize = 20;
const RATE_WINDOW: Duration = Duration::from_secs(3600);

pub async fn run_forwarder(
    store: Arc<MailStore>,
    local_store: Arc<LocalStore>,
    backend: Arc<dyn MailBackend>,
    own_email: String,
    mapping: HashMap<String, String>,
    mut shutdown: watch::Receiver<bool>,
) {
    if mapping.is_empty() {
        info!("Forwarding: no mappings configured");
        return;
    }
    info!("Forwarding: {} mapping(s) active", mapping.len());

    // A `pending` row means a previous run died mid-send and we cannot know
    // whether the mail went out — a duplicate outbound is worse than a mail
    // that stays put, so these are settled as failed, never resent.
    match local_store.settle_interrupted_forwards() {
        Ok(0) => {}
        Ok(n) => warn!(
            "Forwarding: {n} attempt(s) interrupted by the last shutdown marked failed — check the target mailbox for whether they arrived"
        ),
        Err(e) => warn!("Forwarding: could not settle interrupted attempts: {e}"),
    }

    // First time a mapping is seen, stamp its activation. Only mail received
    // after this instant is ever considered for that alias.
    let now = now_ms();
    let mut activation: HashMap<String, i64> = HashMap::new();
    for alias in mapping.keys() {
        let key = format!("forward_activated:{alias}");
        let ms = match local_store.get_meta(&key).and_then(|v| v.parse().ok()) {
            Some(ms) => ms,
            None => {
                if let Err(e) = local_store.set_meta(&key, &now.to_string()) {
                    warn!("Forwarding: could not persist activation for {alias}: {e}");
                }
                now
            }
        };
        activation.insert(alias.clone(), ms);
    }

    // Bounce-loop guard: never forward mail our own account sent. Primary +
    // configured aliases always; the full alias list is best effort (a
    // startup-only snapshot — an alias added later is only covered after the
    // next restart).
    let mut own: HashSet<String> = HashSet::new();
    own.insert(own_email.to_ascii_lowercase());
    own.extend(mapping.keys().cloned());
    match backend.list_aliases().await {
        Ok(overview) => {
            if let Some(p) = overview.primary {
                own.insert(p.to_ascii_lowercase());
            }
            own.extend(
                overview
                    .aliases
                    .iter()
                    .map(|a| a.address.to_ascii_lowercase()),
            );
        }
        Err(e) => warn!(
            "Forwarding: could not load the alias list for the loop guard ({e}); guarding with primary + configured aliases only"
        ),
    }

    let mut done: HashSet<(String, String)> = match local_store.load_forwarded_keys() {
        Ok(keys) => keys.into_iter().collect(),
        Err(e) => {
            error!("Forwarding DISABLED: could not load dedup state: {e}");
            return;
        }
    };
    // Mails already checked and found to address no configured alias — a
    // mail's recipients never change, so skip the `.eml` decrypt+parse on
    // later sweeps.
    let mut no_match: HashSet<String> = HashSet::new();
    let mut rate: HashMap<String, Vec<Instant>> = HashMap::new();

    // Two wake sources: membership changes (new mail) ride the list
    // generation, but `body_loaded` flips on the details generation only —
    // missing either one would leave forwards waiting for an unrelated event.
    let mut list_watch = store.subscribe();
    let mut details_watch = store.subscribe_details();

    loop {
        if *shutdown.borrow() {
            break;
        }
        sweep(
            &store,
            &local_store,
            &*backend,
            &mapping,
            &activation,
            &own,
            &mut done,
            &mut no_match,
            &mut rate,
        )
        .await;
        tokio::select! {
            biased;
            _ = shutdown.changed() => break,
            _ = list_watch.changed() => {}
            _ = details_watch.changed() => {}
        }
    }
    info!("Forwarding worker shutting down");
}

#[allow(clippy::too_many_arguments)]
async fn sweep(
    store: &MailStore,
    local_store: &LocalStore,
    backend: &dyn MailBackend,
    mapping: &HashMap<String, String>,
    activation: &HashMap<String, i64>,
    own: &HashSet<String>,
    done: &mut HashSet<(String, String)>,
    no_match: &mut HashSet<String>,
    rate: &mut HashMap<String, Vec<Instant>>,
) {
    let now = now_ms();
    let max_age_ms = MAX_FORWARD_AGE.as_millis() as i64;

    for folder in store.list_folders().await {
        // Spam stays put, Trash is the user saying no, Sent/Drafts are our
        // own outbound. Everything else is swept: with client-side inbox
        // rules active, alias mail can be filed into a custom folder within
        // seconds of arriving.
        if matches!(
            folder.kind,
            MailSetKind::Spam | MailSetKind::Trash | MailSetKind::Sent | MailSetKind::Draft
        ) {
            continue;
        }
        for m in store.get_folder(&folder.id).await {
            let Some(eid) = m.mail._id.as_ref().map(|id| id.element_id.to_string()) else {
                continue;
            };
            let received = m.mail.receivedDate.as_millis() as i64;
            if now - received > max_age_ms {
                continue;
            }
            if no_match.contains(&eid) {
                continue;
            }
            if own.contains(&m.mail.sender.address.to_ascii_lowercase()) {
                continue;
            }
            // Forward exactly what the mailbox holds: the rendered `.eml`,
            // attachments included. Until it exists in full we wait — the
            // store watches re-trigger the sweep when the body (or a late
            // attachment) lands.
            if !m.body_loaded || m.attachments_pending {
                continue;
            }
            let eml = match local_store.read_eml(&eid) {
                Ok(Some(eml)) => eml,
                Ok(None) => continue,
                Err(e) => {
                    warn!("Forwarding: could not read cached eml {eid}: {e}");
                    continue;
                }
            };
            let parsed = parse_rfc2822(&eml);
            let matches = match_aliases(&parsed, mapping);
            if matches.is_empty() {
                no_match.insert(eid);
                continue;
            }
            for (alias, target) in matches {
                let key = (eid.clone(), alias.to_string());
                if done.contains(&key) {
                    continue;
                }
                if received < *activation.get(alias).unwrap_or(&i64::MAX) {
                    debug!("Forwarding: {eid} predates the {alias} mapping — skipped");
                    continue;
                }
                let stamps = rate.entry(alias.to_string()).or_default();
                stamps.retain(|t| t.elapsed() < RATE_WINDOW);
                if stamps.len() >= RATE_LIMIT_PER_ALIAS {
                    warn!(
                        "Forwarding: rate limit hit for {alias} ({RATE_LIMIT_PER_ALIAS}/h) — {eid} deferred; if this is not a mail flood, suspect a forwarding loop"
                    );
                    continue;
                }
                // Record-then-send: the dedup entry and the pending row are
                // in place before the first byte goes out, so a crash here
                // can only lose a forward, never duplicate one.
                if let Err(e) = local_store.record_forward_pending(&eid, alias, target, now) {
                    error!("Forwarding: could not persist attempt {eid}/{alias}: {e} — send skipped");
                    continue;
                }
                done.insert(key);
                stamps.push(Instant::now());

                // `build_forward` stamps the alias as `from_address`, which is
                // what the send path resolves the sender from — no separate
                // send-as entry point needed.
                let fwd = build_forward(&parsed, alias, target);
                let result = crate::sync::retry(|| backend.send_mail(&fwd)).await;
                match result {
                    Ok(()) => {
                        info!("Forwarded {eid}: {alias} → {target}");
                        if let Err(e) = local_store.set_forward_status(&eid, alias, "sent", None) {
                            warn!("Forwarding: could not record success for {eid}: {e}");
                        }
                    }
                    Err(e) => {
                        warn!("Forwarding {eid} ({alias} → {target}) failed permanently: {e}");
                        let _ = local_store.set_forward_status(&eid, alias, "failed", Some(&e));
                    }
                }
            }
        }
    }
}

/// Which configured aliases does this mail address? Matched against the
/// visible To/Cc only — BCC delivery and mailing-list mail cannot be matched,
/// because the alias never appears in the stored envelope Tuta gives us.
fn match_aliases<'a>(
    parsed: &ParsedMessage,
    mapping: &'a HashMap<String, String>,
) -> Vec<(&'a str, &'a str)> {
    let mut out: Vec<(&str, &str)> = Vec::new();
    for (_, addr) in parsed.to.iter().chain(parsed.cc.iter()) {
        let lowered = addr.to_ascii_lowercase();
        if let Some((alias, target)) = mapping.get_key_value(lowered.as_str()) {
            if !out.iter().any(|(a, _)| *a == alias.as_str()) {
                out.push((alias.as_str(), target.as_str()));
            }
        }
    }
    out
}

/// The outbound copy: From = the alias (original sender's display name kept),
/// Reply-To = the original mail's Reply-To or, failing that, its sender.
/// Subject and attachments ride along verbatim; the body gets a one-line
/// banner naming the original sender. The banner exists because Tuta's
/// outbound gateway does not emit the Reply-To header for external mail
/// (live-verified 2026-07-23: the draft stores our replyTos, the wire copy
/// lacks the header) — the replyTos is still set so replies start working
/// the day Tuta honors it.
fn build_forward(parsed: &ParsedMessage, alias: &str, target: &str) -> ParsedMessage {
    let sender = if parsed.from_name.is_empty() {
        parsed.from_address.clone()
    } else {
        format!("{} <{}>", parsed.from_name, parsed.from_address)
    };
    let banner = format!(
        "<div style=\"font-size:0.85em;color:#666;border-bottom:1px solid #ccc;\
         padding-bottom:6px;margin-bottom:10px\">Forwarded via {} \
         &middot; original sender: {}</div>",
        escape_html(alias),
        escape_html(&sender),
    );
    ParsedMessage {
        from_address: alias.to_string(),
        from_name: parsed.from_name.clone(),
        to: vec![(String::new(), target.to_string())],
        cc: Vec::new(),
        bcc: Vec::new(),
        reply_to: if parsed.reply_to.is_empty() {
            vec![(parsed.from_name.clone(), parsed.from_address.clone())]
        } else {
            parsed.reply_to.clone()
        },
        subject: parsed.subject.clone(),
        body_html: format!("{banner}{}", parsed.body_html),
        // A plaintext-only original stays plaintext: the send path's HTML
        // route is a lossy conversion that cannot round-trip a patch, so
        // forwarding a `git send-email` mail through the HTML body would
        // mangle it. The banner is prepended as text instead of markup.
        body_text: parsed
            .body_text
            .as_ref()
            .map(|text| format!("Forwarded via {alias} · original sender: {sender}\n\n{text}")),
        is_plaintext: parsed.is_plaintext,
        // A forward is a new mail, not a resubmission of the original and
        // not a reply to it. Carrying the original's `Message-ID` would make
        // the send path record the server-assigned id against someone else's
        // id, and thread later submissions onto the wrong mail.
        message_id: None,
        in_reply_to: None,
        attachments: parsed.attachments.clone(),
    }
}

/// The banner interpolates sender-controlled strings (display name, address)
/// into our HTML — escape them so a hostile display name can't inject markup
/// into the forwarded copy.
fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mail::Attachment;

    fn msg(to: Vec<(&str, &str)>, cc: Vec<(&str, &str)>) -> ParsedMessage {
        let pair = |v: Vec<(&str, &str)>| {
            v.into_iter()
                .map(|(n, a)| (n.to_string(), a.to_string()))
                .collect()
        };
        ParsedMessage {
            from_address: "sender@remote.example".into(),
            from_name: "Real Sender".into(),
            to: pair(to),
            cc: pair(cc),
            bcc: vec![],
            reply_to: vec![],
            subject: "Hello".into(),
            body_html: "<p>Hi</p>".into(),
            body_text: None,
            is_plaintext: false,
            message_id: None,
            in_reply_to: None,
            attachments: vec![],
        }
    }

    fn mapping() -> HashMap<String, String> {
        HashMap::from([
            ("svc@thelad.example".to_string(), "me@target.example".to_string()),
            ("two@thelad.example".to_string(), "me@target.example".to_string()),
        ])
    }

    #[test]
    fn match_aliases_checks_to_and_cc_case_insensitively() {
        let map = mapping();
        let m = msg(vec![("", "SVC@Thelad.example")], vec![]);
        assert_eq!(
            match_aliases(&m, &map),
            vec![("svc@thelad.example", "me@target.example")]
        );
        let m = msg(vec![("", "other@x.example")], vec![("", "two@thelad.example")]);
        assert_eq!(
            match_aliases(&m, &map),
            vec![("two@thelad.example", "me@target.example")]
        );
        let m = msg(vec![("", "other@x.example")], vec![]);
        assert!(match_aliases(&m, &map).is_empty());
    }

    #[test]
    fn match_aliases_dedups_and_collects_multiple() {
        let map = mapping();
        // Same alias in To and Cc → once; two different aliases → both.
        let m = msg(
            vec![("", "svc@thelad.example"), ("", "two@thelad.example")],
            vec![("", "svc@thelad.example")],
        );
        let got = match_aliases(&m, &map);
        assert_eq!(got.len(), 2);
        assert!(got.contains(&("svc@thelad.example", "me@target.example")));
        assert!(got.contains(&("two@thelad.example", "me@target.example")));
    }

    #[test]
    fn build_forward_stamps_alias_and_reply_to_fallback() {
        let m = msg(vec![("", "svc@thelad.example")], vec![]);
        let fwd = build_forward(&m, "svc@thelad.example", "me@target.example");
        assert_eq!(fwd.from_address, "svc@thelad.example");
        assert_eq!(fwd.from_name, "Real Sender");
        assert_eq!(fwd.to, vec![(String::new(), "me@target.example".to_string())]);
        assert!(fwd.cc.is_empty() && fwd.bcc.is_empty());
        // No original Reply-To → falls back to the original sender.
        assert_eq!(
            fwd.reply_to,
            vec![("Real Sender".to_string(), "sender@remote.example".to_string())]
        );
        assert_eq!(fwd.subject, "Hello");
        // Banner (original sender named, escaped) followed by the untouched body.
        assert!(fwd.body_html.ends_with("<p>Hi</p>"));
        assert!(fwd
            .body_html
            .contains("original sender: Real Sender &lt;sender@remote.example&gt;"));
        assert!(fwd.body_html.contains("Forwarded via svc@thelad.example"));
    }

    #[test]
    fn build_forward_banner_escapes_hostile_display_name() {
        let mut m = msg(vec![("", "svc@thelad.example")], vec![]);
        m.from_name = "<script>alert(1)</script>".into();
        let fwd = build_forward(&m, "svc@thelad.example", "me@target.example");
        assert!(!fwd.body_html.contains("<script>"));
        assert!(fwd.body_html.contains("&lt;script&gt;"));
        // The real body is appended after the banner untouched.
        assert!(fwd.body_html.ends_with("<p>Hi</p>"));
    }

    #[test]
    fn build_forward_honors_original_reply_to_and_attachments() {
        let mut m = msg(vec![("", "svc@thelad.example")], vec![]);
        m.reply_to = vec![("List".to_string(), "list-reply@remote.example".to_string())];
        m.attachments = vec![Attachment {
            filename: "a.pdf".into(),
            mime_type: "application/pdf".into(),
            data: vec![1, 2, 3],
        }];
        let fwd = build_forward(&m, "svc@thelad.example", "me@target.example");
        assert_eq!(
            fwd.reply_to,
            vec![("List".to_string(), "list-reply@remote.example".to_string())]
        );
        assert_eq!(fwd.attachments.len(), 1);
        assert_eq!(fwd.attachments[0].filename, "a.pdf");
    }
}
