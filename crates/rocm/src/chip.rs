//! What LLVM has to know about a chip.

/// A chip as HIP describes it.
pub(crate) struct Chip {
    /// The whole name, which code has to match, such as `gfx1032` or
    /// `gfx90a:sramecc+:xnack-`.
    pub id: String,

    /// The threads of a subgroup. Newer chips can run 64 as well, but have registers for
    /// the number that HIP tells.
    pub subgroup: u32,
}

impl Chip {
    /// Returns the name that LLVM has for the processor.
    pub fn cpu(&self) -> &str {
        self.id.split(':').next().unwrap_or(&self.id)
    }

    /// Returns the features for LLVM: the subgroup size, and the settings of the card.
    pub fn features(&self) -> String {
        let mut out = format!("+wavefrontsize{}", self.subgroup);

        for setting in self.id.split(':').skip(1) {
            let (name, sign) = setting.split_at(setting.len().saturating_sub(1));
            out += &format!(",{sign}{name}");
        }

        out
    }
}
