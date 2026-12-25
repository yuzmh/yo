//! What the name of a chip tells.

/// A chip as HIP names it, such as `gfx1032` or `gfx90a:sramecc+:xnack-`.
#[derive(Clone, Debug)]
pub(crate) struct Chip {
    /// The whole name, which code has to match.
    pub id: String,

    /// The generation, such as 10.
    major: u32,
}

impl Chip {
    /// Reads a name.
    pub fn new(id: &str) -> Option<Self> {
        let digits = id.split(':').next()?.strip_prefix("gfx")?;
        // The last two digits are the minor version and the stepping.
        let major = digits.get(..digits.len().checked_sub(2)?)?.parse().ok()?;

        Some(Self {
            id: id.into(),
            major,
        })
    }

    /// Returns the name that LLVM has for the processor.
    pub fn cpu(&self) -> &str {
        self.id.split(':').next().unwrap_or(&self.id)
    }

    /// Returns the features for LLVM: the subgroup size, and the settings of the card.
    pub fn features(&self) -> String {
        let mut out = format!("+wavefrontsize{}", self.subgroup());

        for setting in self.id.split(':').skip(1) {
            let (name, sign) = setting.split_at(setting.len().saturating_sub(1));
            out += &format!(",{sign}{name}");
        }

        out
    }

    /// Returns the threads of a subgroup. Newer chips can run 64, but 32 is what their
    /// registers have room for.
    pub fn subgroup(&self) -> u32 {
        if self.major >= 10 { 32 } else { 64 }
    }

    /// Returns whether there are instructions for half precision.
    pub fn has_f16(&self) -> bool {
        self.major >= 8
    }
}
