//! Fields that define model semantics and their frozen v1 carry and manifest encodings. Recipe
//! coefficients define the objective. Model semantics come from fields in these encodings. Add
//! future encodings as new versions. Changing v1 would invalidate saved identities. The optional
//! `mixed` member appears only for mixed encoders, preserving existing identity bytes.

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
    /// v1 carry identity JSON. Reward is `"scalar"` below two bins and
    /// `"categorical:{bins}:{range f32 bits}"`.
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

    /// Two-lane, non-cryptographic FNV-1a fingerprint of [`carry_json_v1`](Self::carry_json_v1).
    /// This avoids checkpoint dependencies in default builds.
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

    /// v1 manifest identity JSON with reward bins and range as numbers. Manifests store its
    /// SHA-256 as `architecture.semantic_identity`.
    #[cfg(feature = "checkpoint")]
    pub(crate) fn manifest_json_v1(&self) -> String {
        format!(
            "{{{},\"reward_bins\":{},\"reward_symlog_range\":{}}}",
            self.shared_json_fields(),
            self.reward_bins,
            self.reward_symlog_range
        )
    }

    /// Shared members appear in the same order in both encodings. Optional `mixed` follows `unimix`
    /// in packing order as `[{"state":D},{"pixels":[C,H,W]}, …]`.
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
