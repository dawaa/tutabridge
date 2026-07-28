use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Config {
    pub email: String,
    pub imap_port: u16,
    pub smtp_port: u16,
    #[serde(default = "default_api_url")]
    pub api_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_password: Option<String>,
    #[serde(default = "default_sync_limit")]
    pub sync_limit: usize,
    /// MCP server read permission. `Disabled` (the default) means the
    /// server isn't started at all.
    #[serde(default)]
    pub mcp_permission: McpPermission,
    #[serde(default = "default_mcp_port")]
    pub mcp_port: u16,
    /// Address the MCP server binds to. Loopback by default; set to e.g.
    /// `0.0.0.0` to reach the server from other hosts/containers. Anything
    /// non-loopback exposes mailbox reads to the network, gated only by the
    /// bearer token (`bridge_password`) — do this on trusted networks only.
    #[serde(default = "default_mcp_bind")]
    pub mcp_bind: String,
    /// Per-operation opt-ins for MCP write tools. Everything defaults to off;
    /// each operation must be enabled individually (`[mcp_write]` table).
    #[serde(default)]
    pub mcp_write: McpWrite,
    /// Directory the MCP attachment tools save decrypted attachments into.
    /// Unset (the default) means `list_attachments` / `get_attachment` are
    /// not offered at all. Every file `get_attachment` writes below this
    /// directory is decrypted mail content at rest — point it somewhere
    /// with appropriate protections (and mount it into the container when
    /// running dockerized).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp_attachments_dir: Option<PathBuf>,
    /// Alias→target forwarding (`[forwarding]` table): new inbound mail
    /// addressed to an alias key is re-sent to its target address, From =
    /// the alias, Reply-To = the original sender. Config-file only — no MCP
    /// tool can create, edit, or trigger a forward. A mapping applies only
    /// to mail received after it was first configured, never retroactively.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub forwarding: HashMap<String, String>,
}

/// Validate the `[forwarding]` table and normalize every address to
/// lowercase. Returns the normalized map, or a description of the first
/// problem. Refused outright: malformed addresses, an alias mapped to
/// itself, two keys that collide after lowercasing, and a target that is
/// itself a forwarded alias (mail would bounce between the two mappings
/// forever — the internal loop case; external loops are rate-limited at
/// runtime instead, since we cannot see a remote mailbox's rules).
pub fn validate_forwarding(
    map: &HashMap<String, String>,
) -> Result<HashMap<String, String>, String> {
    fn plausible(addr: &str) -> bool {
        matches!(addr.split_once('@'), Some((l, d)) if !l.is_empty() && d.contains('.'))
    }
    let mut out = HashMap::with_capacity(map.len());
    for (alias, target) in map {
        let a = alias.trim().to_ascii_lowercase();
        let t = target.trim().to_ascii_lowercase();
        if !plausible(&a) {
            return Err(format!("forwarding alias {alias:?} is not a mail address"));
        }
        if !plausible(&t) {
            return Err(format!(
                "forwarding target {target:?} (for alias {a}) is not a mail address"
            ));
        }
        if a == t {
            return Err(format!("forwarding alias {a} maps to itself"));
        }
        if out.insert(a.clone(), t).is_some() {
            return Err(format!("forwarding alias {a} is configured twice"));
        }
    }
    for (alias, target) in &out {
        if out.contains_key(target.as_str()) {
            return Err(format!(
                "forwarding target {target} (for alias {alias}) is itself a forwarded alias — cycle refused"
            ));
        }
    }
    Ok(out)
}

/// Which mutating MCP tools are unlocked. Each flag gates one operation class
/// independently; a flag that is absent from the config is off. With every
/// flag off (the default) the MCP server exposes no write tool at all —
/// equivalent to the previous strictly-read-only behaviour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct McpWrite {
    /// Attach/detach *existing* labels on mails (`add_label`, `remove_label`).
    /// Reversible; cannot create or alter labels themselves.
    pub apply_label: bool,
    /// Create new labels (`create_label`).
    pub create_label: bool,
    /// Rename/recolor existing labels (`edit_label`). Affects how every
    /// already-labelled mail is presented. There is deliberately no delete.
    pub edit_label: bool,
    /// Move mails between folders (`move_mail`). Trash and Spam are refused
    /// as targets — Tuta auto-empties both, so filing there would be deletion
    /// by another name.
    pub r#move: bool,
    /// Manage inbox rules (`create_inbox_rule`, `edit_inbox_rule`,
    /// `delete_inbox_rule`). Rules are account settings evaluated by Tuta
    /// *clients*, not the server. Trash is refused as a target; Spam is
    /// allowed (block-sender rules, mirroring the official client). Reading
    /// rules (`list_inbox_rules`) is always on, like the other reads.
    pub inbox_rules: bool,
    /// Manage mail-address aliases (`create_alias`, `set_alias_status`,
    /// `delete_alias`). Activate/deactivate exists only for Tuta-domain
    /// aliases; custom-domain aliases are created/deleted outright (the
    /// server has no disabled state for them). Never touches mail — a
    /// removed alias only bounces *new* inbound. Reading (`list_aliases`)
    /// is always on, like the other reads.
    pub aliases: bool,
    /// Set the read/unread state of mails (`mark_read`, `mark_unread`).
    /// Metadata-only and fully reversible; never touches content or
    /// placement. Server-side, so every Tuta client reflects it.
    pub mark_read: bool,
}

impl McpWrite {
    /// Is at least one write operation unlocked?
    pub fn any_enabled(self) -> bool {
        self.apply_label
            || self.create_label
            || self.edit_label
            || self.r#move
            || self.inbox_rules
            || self.aliases
            || self.mark_read
    }
}

/// What a connected LLM may read over the MCP server. The tiers differ only in
/// how much they let a client *read*; mutating tools are gated separately and
/// per-operation by [`McpWrite`] (all off by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum McpPermission {
    /// Server off.
    #[default]
    Disabled,
    /// Folder list, metadata search (subject / sender / date), and message
    /// headers only — never body content.
    Metadata,
    /// Everything `Metadata` allows, plus full-text body search and message
    /// body content.
    Full,
}

impl McpPermission {
    /// May tools read message body content (and search bodies)?
    pub fn allows_body(self) -> bool {
        matches!(self, McpPermission::Full)
    }

    /// Is the MCP server enabled at all?
    pub fn is_enabled(self) -> bool {
        !matches!(self, McpPermission::Disabled)
    }
}

fn default_sync_limit() -> usize {
    500
}

fn default_mcp_port() -> u16 {
    1944
}

fn default_mcp_bind() -> String {
    "127.0.0.1".to_string()
}

fn default_api_url() -> String {
    "https://app.tuta.com".to_string()
}

impl Default for Config {
    fn default() -> Self {
        Self {
            email: String::new(),
            imap_port: 1143,
            smtp_port: 1025,
            api_url: default_api_url(),
            bridge_password: None,
            sync_limit: default_sync_limit(),
            mcp_permission: McpPermission::default(),
            mcp_port: default_mcp_port(),
            mcp_bind: default_mcp_bind(),
            mcp_write: McpWrite::default(),
            mcp_attachments_dir: None,
            forwarding: HashMap::new(),
        }
    }
}

fn data_dir() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("tutabridge")
}

pub fn config_path() -> PathBuf {
    data_dir().join("config.toml")
}

pub fn store_db_path() -> PathBuf {
    data_dir().join("store.db")
}

pub fn store_mails_dir() -> PathBuf {
    data_dir().join("mails")
}

pub fn load_config() -> Result<Option<Config>, Box<dyn std::error::Error>> {
    let path = config_path();
    if path.exists() {
        // The file holds the bridge password; heal installs whose config was
        // written before files were created owner-only.
        crate::fs_private::tighten(&path);
        let content = std::fs::read_to_string(&path)?;
        Ok(Some(toml::from_str(&content)?))
    } else {
        Ok(None)
    }
}

pub fn save_config(cfg: &Config) -> Result<(), Box<dyn std::error::Error>> {
    let path = config_path();
    crate::fs_private::create_dir_all_private(path.parent().unwrap())?;
    let content = toml::to_string_pretty(cfg)?;
    crate::fs_private::write_private(&path, &content)?;
    Ok(())
}

pub fn ensure_bridge_password(config: &mut Config) -> Result<String, Box<dyn std::error::Error>> {
    if let Some(ref pw) = config.bridge_password {
        return Ok(pw.clone());
    }
    let password = generate_bridge_password();
    config.bridge_password = Some(password.clone());
    save_config(config)?;
    Ok(password)
}

pub fn regenerate_bridge_password(
    config: &mut Config,
) -> Result<String, Box<dyn std::error::Error>> {
    let password = generate_bridge_password();
    config.bridge_password = Some(password.clone());
    save_config(config)?;
    Ok(password)
}

fn generate_bridge_password() -> String {
    use rand::Rng;
    const CHARSET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789";
    let mut rng = rand::thread_rng();
    let mut group = || -> String {
        (0..5)
            .map(|_| CHARSET[rng.gen_range(0..CHARSET.len())] as char)
            .collect()
    };
    format!("{}-{}-{}-{}", group(), group(), group(), group())
}

#[cfg(test)]
fn parse_config(content: &str) -> Result<Config, toml::de::Error> {
    toml::from_str(content)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let cfg = Config::default();
        assert_eq!(cfg.email, "");
        assert_eq!(cfg.imap_port, 1143);
        assert_eq!(cfg.smtp_port, 1025);
        assert_eq!(cfg.api_url, "https://app.tuta.com");
    }

    #[test]
    fn test_parse_full_config() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1993
smtp_port = 1587
api_url = "https://custom.tuta.com"
"#;
        let cfg = parse_config(toml).unwrap();
        assert_eq!(cfg.email, "test@tuta.com");
        assert_eq!(cfg.imap_port, 1993);
        assert_eq!(cfg.smtp_port, 1587);
        assert_eq!(cfg.api_url, "https://custom.tuta.com");
    }

    #[test]
    fn test_parse_minimal_config() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025
"#;
        let cfg = parse_config(toml).unwrap();
        assert_eq!(cfg.email, "test@tuta.com");
        assert_eq!(cfg.api_url, "https://app.tuta.com");
    }

    #[test]
    fn test_parse_config_missing_email() {
        let toml = r#"
imap_port = 1143
smtp_port = 1025
"#;
        let result = parse_config(toml);
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_config_invalid_port_type() {
        let toml = r#"
email = "test@tuta.com"
imap_port = "not_a_number"
smtp_port = 1025
"#;
        let result = parse_config(toml);
        assert!(result.is_err());
    }

    #[test]
    fn test_config_roundtrip() {
        let cfg = Config {
            email: "roundtrip@tuta.com".to_string(),
            imap_port: 2143,
            smtp_port: 2025,
            api_url: "https://app.tuta.com".to_string(),
            bridge_password: None,
            sync_limit: 500,
            mcp_permission: McpPermission::Full,
            mcp_port: 1944,
            mcp_bind: "127.0.0.1".to_string(),
            mcp_write: McpWrite {
                apply_label: true,
                ..Default::default()
            },
            mcp_attachments_dir: Some(PathBuf::from("/tmp/attachments")),
            forwarding: HashMap::from([(
                "svc@thelad.example".to_string(),
                "target@example.com".to_string(),
            )]),
        };
        let serialized = toml::to_string_pretty(&cfg).unwrap();
        let deserialized: Config = toml::from_str(&serialized).unwrap();
        assert_eq!(cfg, deserialized);
    }

    #[test]
    fn test_mcp_permission_defaults_disabled() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025
"#;
        let cfg = parse_config(toml).unwrap();
        assert_eq!(cfg.mcp_permission, McpPermission::Disabled);
        assert!(!cfg.mcp_permission.is_enabled());
        assert_eq!(cfg.mcp_port, 1944);
    }

    #[test]
    fn test_mcp_permission_parses_and_gates_body() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025
mcp_permission = "metadata"
mcp_port = 9999
"#;
        let cfg = parse_config(toml).unwrap();
        assert_eq!(cfg.mcp_permission, McpPermission::Metadata);
        assert!(cfg.mcp_permission.is_enabled());
        assert!(!cfg.mcp_permission.allows_body());
        assert_eq!(cfg.mcp_port, 9999);
    }

    #[test]
    fn test_mcp_attachments_dir_defaults_off_and_parses() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025
"#;
        let cfg = parse_config(toml).unwrap();
        assert_eq!(cfg.mcp_attachments_dir, None);

        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025
mcp_attachments_dir = "/attachments"
"#;
        let cfg = parse_config(toml).unwrap();
        assert_eq!(cfg.mcp_attachments_dir, Some(PathBuf::from("/attachments")));
    }

    #[test]
    fn test_mcp_write_defaults_all_off() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025
mcp_permission = "full"
"#;
        let cfg = parse_config(toml).unwrap();
        assert_eq!(cfg.mcp_write, McpWrite::default());
        assert!(!cfg.mcp_write.apply_label);
        assert!(!cfg.mcp_write.create_label);
        assert!(!cfg.mcp_write.edit_label);
        assert!(!cfg.mcp_write.r#move);
        assert!(!cfg.mcp_write.inbox_rules);
        assert!(!cfg.mcp_write.aliases);
        assert!(!cfg.mcp_write.mark_read);
        assert!(!cfg.mcp_write.any_enabled());
    }

    #[test]
    fn test_mcp_write_flags_are_independent() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025

[mcp_write]
apply_label = true
"#;
        let cfg = parse_config(toml).unwrap();
        assert!(cfg.mcp_write.apply_label);
        // Enabling one operation must not unlock any other.
        assert!(!cfg.mcp_write.create_label);
        assert!(!cfg.mcp_write.edit_label);
        assert!(!cfg.mcp_write.r#move);
        assert!(!cfg.mcp_write.inbox_rules);
        assert!(!cfg.mcp_write.aliases);
        assert!(!cfg.mcp_write.mark_read);
        assert!(cfg.mcp_write.any_enabled());
    }

    #[test]
    fn test_mcp_write_move_key_spelling() {
        // The `move` flag must parse under its plain TOML name (it's a raw
        // identifier in Rust).
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025

[mcp_write]
move = true
inbox_rules = true
"#;
        let cfg = parse_config(toml).unwrap();
        assert!(cfg.mcp_write.r#move);
        assert!(cfg.mcp_write.inbox_rules);
        assert!(cfg.mcp_write.any_enabled());
        // Every flag counts towards any_enabled on its own.
        for flags in [
            McpWrite {
                apply_label: true,
                ..Default::default()
            },
            McpWrite {
                create_label: true,
                ..Default::default()
            },
            McpWrite {
                edit_label: true,
                ..Default::default()
            },
            McpWrite {
                r#move: true,
                ..Default::default()
            },
            McpWrite {
                inbox_rules: true,
                ..Default::default()
            },
            McpWrite {
                aliases: true,
                ..Default::default()
            },
            McpWrite {
                mark_read: true,
                ..Default::default()
            },
        ] {
            assert!(flags.any_enabled());
        }
        assert!(!McpWrite::default().any_enabled());
    }

    #[test]
    fn test_forwarding_defaults_empty_and_parses() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025
"#;
        let cfg = parse_config(toml).unwrap();
        assert!(cfg.forwarding.is_empty());

        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025

[forwarding]
"svc@thelad.example" = "me@example.com"
"other@thelad.example" = "me@example.com"
"#;
        let cfg = parse_config(toml).unwrap();
        assert_eq!(cfg.forwarding.len(), 2);
        assert_eq!(
            cfg.forwarding["svc@thelad.example"],
            "me@example.com".to_string()
        );
    }

    #[test]
    fn test_validate_forwarding_normalizes_case() {
        let map = HashMap::from([(
            "Svc@Thelad.example".to_string(),
            "Me@Example.COM".to_string(),
        )]);
        let out = validate_forwarding(&map).unwrap();
        assert_eq!(out["svc@thelad.example"], "me@example.com");
    }

    #[test]
    fn test_validate_forwarding_refusals() {
        // Not an address.
        for bad in ["nodomain", "@x.com", "a@nodot"] {
            let map = HashMap::from([(bad.to_string(), "me@example.com".to_string())]);
            assert!(validate_forwarding(&map).is_err(), "alias {bad:?}");
            let map = HashMap::from([("a@b.example".to_string(), bad.to_string())]);
            assert!(validate_forwarding(&map).is_err(), "target {bad:?}");
        }
        // Self-map (also case-insensitively).
        let map = HashMap::from([("a@b.example".to_string(), "A@B.example".to_string())]);
        assert!(validate_forwarding(&map).is_err());
        // Two keys colliding after lowercasing.
        let map = HashMap::from([
            ("a@b.example".to_string(), "x@y.example".to_string()),
            ("A@b.example".to_string(), "z@y.example".to_string()),
        ]);
        assert!(validate_forwarding(&map).is_err());
        // Target that is itself a forwarded alias — internal cycle.
        let map = HashMap::from([
            ("a@b.example".to_string(), "c@d.example".to_string()),
            ("c@d.example".to_string(), "e@f.example".to_string()),
        ]);
        assert!(validate_forwarding(&map).is_err());
    }

    #[test]
    fn test_parse_config_extra_fields_ignored() {
        let toml = r#"
email = "test@tuta.com"
imap_port = 1143
smtp_port = 1025
unknown_field = "ignored"
"#;
        // toml by default errors on unknown fields with deny_unknown_fields,
        // but serde default is to ignore them
        let result = parse_config(toml);
        assert!(result.is_ok());
    }
}
