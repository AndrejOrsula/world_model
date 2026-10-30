//! Model-semantic identity of a dynamics model: the fields a model's meaning depends on, named
//! once, and the two version-1 encodings of them that carries and inference manifests were written
//! with.
//!
//! Training-recipe coefficients (free bits, KL balance and scale) are excluded: they change the
//! objective, not what the weights mean. Both encodings are frozen. The carry digest is compared in
//! memory against every carry and posterior a model produced, and the manifest digest is stored in
//! every saved inference manifest, so editing either encoding would invalidate values that already
//! exist; a new encoding is a new version beside these. The optional `mixed` member appears only
//! for models with a mixed encoder. No earlier version could build one, so existing identities
//! retain their bytes.

use crate::config::ObservationPart;
use crate::data::ActionSchema;

/// The model-semantic fields of a dynamics model configuration.
pub(crate) struct SemanticFields<'a> {
    pub(crate) hidden: usize,
    pub(crate) groups: usize,
    pub(crate) classes: usize,
    pub(crate) feature: usize,
    pub(crate) obs_dim: usize,
    pub(crate) n_actions: usize,
    pub(crate) action_schema: &'a ActionSchema,
    pub(crate) pixel: Option<(usize, usize, usize)>,
    pub(crate) mixed: Option<&'a [ObservationPart]>,
    pub(crate) unimix: f32,
    pub(crate) reward_bins: usize,
    pub(crate) reward_symlog_range: f32,
}

impl SemanticFields<'_> {
    /// Carry identity JSON, version 1. The reward head is `"scalar"` below two bins, whatever
    /// its unused range, and `"categorical:{bins}:{range f32 bits}"` from two bins on.
    pub(crate) fn carry_json_v1(&self) -> String {
        let reward = if self.reward_bins >= 2 {
            format!(
                "categorical:{}:{:08x}",
                self.reward_bins,
                self.reward_symlog_range.to_bits()
            )
        } else {
            "scalar".to_owned()
        };
        format!("{{{},\"reward\":\"{reward}\"}}", self.shared_json_fields())
    }

    /// Two independent FNV-1a lanes over [`carry_json_v1`](Self::carry_json_v1): a stable,
    /// non-cryptographic fingerprint that keeps the default inference build free of checkpoint
    /// dependencies, with two lanes to make accidental collisions unlikely.
    pub(crate) fn carry_digest_v1(&self) -> u128 {
        let identity = self.carry_json_v1();
        let mut a = 0xcbf2_9ce4_8422_2325u64;
        let mut b = 0x8422_2325_cbf2_9ce4u64;
        for byte in identity.bytes() {
            a = (a ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            b = (b ^ u64::from(byte.rotate_left(1))).wrapping_mul(0x0000_0100_0000_01b3);
        }
        (u128::from(a) << 64) | u128::from(b)
    }

    /// Inference-manifest identity JSON, version 1: the reward bins and range as plain numbers.
    /// A manifest stores the SHA-256 of these bytes as `architecture.semantic_identity`.
    #[cfg(feature = "checkpoint")]
    pub(crate) fn manifest_json_v1(&self) -> String {
        format!(
            "{{{},\"reward_bins\":{},\"reward_symlog_range\":{}}}",
            self.shared_json_fields(),
            self.reward_bins,
            self.reward_symlog_range
        )
    }

    /// The members both encodings spell identically, in their shared order. `mixed` follows
    /// `unimix` only when set, as `[{"state":D},{"pixels":[C,H,W]}, …]` in packing order.
    fn shared_json_fields(&self) -> String {
        let pixel = match self.pixel {
            Some((channels, height, width)) => format!("[{channels},{height},{width}]"),
            None => "null".to_owned(),
        };
        let mixed = self.mixed.map_or_else(String::new, |parts| {
            let parts = parts
                .iter()
                .map(|part| match *part {
                    ObservationPart::State { dim } => format!("{{\"state\":{dim}}}"),
                    ObservationPart::Pixels {
                        channels,
                        height,
                        width,
                    } => format!("{{\"pixels\":[{channels},{height},{width}]}}"),
                })
                .collect::<Vec<_>>()
                .join(",");
            format!(",\"mixed\":[{parts}]")
        });
        format!(
            "\"hidden\":{},\"groups\":{},\"classes\":{},\"feature\":{},\"obs_dim\":{},\"n_actions\":{},\"action_schema\":\"{}\",\"pixel\":{pixel},\"unimix\":{}{mixed}",
            self.hidden,
            self.groups,
            self.classes,
            self.feature,
            self.obs_dim,
            self.n_actions,
            self.action_schema.semantic_identity_material(),
            self.unimix,
        )
    }
}
