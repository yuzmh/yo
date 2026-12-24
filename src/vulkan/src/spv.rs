//! SPIR-V modules as words.
//!
//! A module is a list of sections in a fixed order. [`Module`] collects each of
//! them, gives equal types and constants the same id, and joins the sections at the
//! end. It knows the format, but nothing of kernels.

use std::fmt::Write;

use rustc_hash::FxHashMap;

/// The name of a type, value or label.
pub(crate) type Id = u32;

/// What stands in front of the operands of an instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    /// Nothing.
    Plain,

    /// The id that it defines.
    Defines,

    /// The type, and the id of the result.
    Typed,
}

macro_rules! instructions {
    ($($name:ident $code:literal $form:ident;)*) => {
        /// An instruction of SPIR-V.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(u16)]
        pub(crate) enum Spv { $($name = $code,)* }

        const FORMS: &[(u16, &str, Form)] = &[$(($code, stringify!($name), Form::$form),)*];
    };
}

instructions! {
    Extension 10 Plain;
    ExtInstImport 11 Defines;
    ExtInst 12 Typed;
    MemoryModel 14 Plain;
    EntryPoint 15 Plain;
    ExecutionMode 16 Plain;
    Capability 17 Plain;
    TypeVoid 19 Defines;
    TypeBool 20 Defines;
    TypeInt 21 Defines;
    TypeFloat 22 Defines;
    TypeVector 23 Defines;
    TypeArray 28 Defines;
    TypeRuntimeArray 29 Defines;
    TypeStruct 30 Defines;
    TypePointer 32 Defines;
    TypeFunction 33 Defines;
    ConstantTrue 41 Typed;
    ConstantFalse 42 Typed;
    Constant 43 Typed;
    SpecConstant 50 Typed;
    Function 54 Typed;
    FunctionEnd 56 Plain;
    Variable 59 Typed;
    Load 61 Typed;
    Store 62 Plain;
    AccessChain 65 Typed;
    Decorate 71 Plain;
    MemberDecorate 72 Plain;
    CompositeConstruct 80 Typed;
    CompositeExtract 81 Typed;
    ConvertFToU 109 Typed;
    ConvertFToS 110 Typed;
    ConvertSToF 111 Typed;
    ConvertUToF 112 Typed;
    UConvert 113 Typed;
    SConvert 114 Typed;
    FConvert 115 Typed;
    Bitcast 124 Typed;
    FNegate 127 Typed;
    IAdd 128 Typed;
    FAdd 129 Typed;
    ISub 130 Typed;
    FSub 131 Typed;
    IMul 132 Typed;
    FMul 133 Typed;
    UDiv 134 Typed;
    SDiv 135 Typed;
    FDiv 136 Typed;
    UMod 137 Typed;
    UMulExtended 151 Typed;
    SMulExtended 152 Typed;
    LogicalEqual 164 Typed;
    LogicalNotEqual 165 Typed;
    LogicalOr 166 Typed;
    LogicalAnd 167 Typed;
    LogicalNot 168 Typed;
    Select 169 Typed;
    IEqual 170 Typed;
    INotEqual 171 Typed;
    ULessThan 176 Typed;
    SLessThan 177 Typed;
    ULessThanEqual 178 Typed;
    SLessThanEqual 179 Typed;
    FOrdEqual 180 Typed;
    FUnordNotEqual 183 Typed;
    FOrdLessThan 184 Typed;
    FOrdLessThanEqual 188 Typed;
    ShiftRightLogical 194 Typed;
    ShiftRightArithmetic 195 Typed;
    ShiftLeftLogical 196 Typed;
    BitwiseOr 197 Typed;
    BitwiseXor 198 Typed;
    BitwiseAnd 199 Typed;
    BitFieldSExtract 202 Typed;
    BitReverse 204 Typed;
    BitCount 205 Typed;
    ControlBarrier 224 Plain;
    AtomicLoad 227 Typed;
    AtomicExchange 229 Typed;
    AtomicCompareExchange 230 Typed;
    AtomicIAdd 234 Typed;
    AtomicSMin 236 Typed;
    AtomicUMin 237 Typed;
    AtomicSMax 238 Typed;
    AtomicUMax 239 Typed;
    AtomicAnd 240 Typed;
    AtomicOr 241 Typed;
    AtomicXor 242 Typed;
    Phi 245 Typed;
    LoopMerge 246 Plain;
    SelectionMerge 247 Plain;
    Label 248 Defines;
    Branch 249 Plain;
    BranchConditional 250 Plain;
    Return 253 Plain;
    ExecutionModeId 331 Plain;
    GroupIAdd 349 Typed;
    GroupFAdd 350 Typed;
    GroupIMul 351 Typed;
    GroupFMul 352 Typed;
    GroupSMin 353 Typed;
    GroupUMin 354 Typed;
    GroupFMin 355 Typed;
    GroupSMax 356 Typed;
    GroupUMax 357 Typed;
    GroupFMax 358 Typed;
    GroupAnd 359 Typed;
    GroupOr 360 Typed;
    GroupXor 361 Typed;
    FmaKHR 4427 Typed;
    SDot 4450 Typed;
    UDot 4451 Typed;
    SUDot 4452 Typed;
    AtomicFAddEXT 6035 Typed;
}

/// Instructions of the set `GLSL.std.450`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Glsl {
    RoundEven = 2,
    Trunc = 3,
    FAbs = 4,
    Floor = 8,
    Ceil = 9,
    Sin = 13,
    Cos = 14,
    Tanh = 21,
    Pow = 26,
    Exp = 27,
    Log = 28,
    Exp2 = 29,
    Log2 = 30,
    Sqrt = 31,
    FMin = 37,
    UMin = 38,
    SMin = 39,
    FMax = 40,
    UMax = 41,
    SMax = 42,
    Fma = 50,
    PackHalf = 58,
    UnpackHalf = 62,
    FindILsb = 73,
    FindUMsb = 75,
    NMin = 79,
    NMax = 80,
}

/// A feature that a module has to name before it uses it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Capability {
    Shader = 1,
    Float16 = 9,
    Float64 = 10,
    Int64 = 11,
    Int64Atomics = 12,
    Int16 = 22,
    Int8 = 39,
    GroupNonUniform = 61,
    GroupNonUniformArithmetic = 63,
    Storage16 = 4433,
    Storage8 = 4448,
    DenormPreserve = 4464,
    SignedZeroInfNanPreserve = 4466,
    RoundingModeRte = 4467,
    VulkanMemoryModel = 5345,
    PhysicalStorageBufferAddresses = 5347,
    DotProductPacked = 6018,
    DotProduct = 6019,
    Fma = 6030,
    AtomicFloat32Add = 6033,
}

/// Where a variable lives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    Input = 1,
    Workgroup = 4,
    Function = 7,
    PushConstant = 9,
    Physical = 5349,
}

/// A module under construction.
#[derive(Default)]
pub(crate) struct Module {
    next: Id,
    capabilities: Vec<Capability>,
    extensions: Vec<u32>,
    modes: Vec<u32>,
    decorations: Vec<u32>,
    globals: Vec<u32>,

    /// Variables of the function, which come before anything else in it.
    locals: Vec<u32>,

    /// What the kernel computes first. These values are visible everywhere.
    start: Vec<u32>,
    pub body: Vec<u32>,

    /// Global variables, which the entry point lists.
    interface: Vec<Id>,

    /// Ids of types and constants by instruction and operands.
    known: FxHashMap<[u32; 4], Id>,
}

/// The set `GLSL.std.450`.
const GLSL: Id = 1;

/// The function of the kernel.
const MAIN: Id = 2;

/// The block that the function starts with.
pub(crate) const ENTRY: Id = 3;

impl Module {
    pub fn new() -> Self {
        Self {
            next: ENTRY + 1,
            ..Self::default()
        }
    }

    pub fn id(&mut self) -> Id {
        self.next += 1;

        self.next - 1
    }

    pub fn require(&mut self, what: Capability) {
        if !self.capabilities.contains(&what) {
            self.capabilities.push(what);
        }
    }

    /// Requires a capability that an extension defines.
    pub fn require_from(&mut self, extension: &str, what: Capability) {
        if !self.capabilities.contains(&what) {
            self.capabilities.push(what);
            write(&mut self.extensions, Spv::Extension, &text(extension));
        }
    }

    /// Adds a property of the kernel.
    pub fn mode(&mut self, op: Spv, words: &[u32]) {
        begin(&mut self.modes, op, words.len() + 1);
        self.modes.push(MAIN);
        self.modes.extend_from_slice(words);
    }

    pub fn decorate(&mut self, words: &[u32]) {
        write(&mut self.decorations, Spv::Decorate, words);
    }

    pub fn decorate_member(&mut self, words: &[u32]) {
        write(&mut self.decorations, Spv::MemberDecorate, words);
    }

    /// Returns the type of an instruction and up to two operands.
    pub fn ty(&mut self, op: Spv, words: &[u32]) -> Id {
        let key = key(op, words);
        if let Some(&id) = self.known.get(&key) {
            return id;
        }

        let id = self.new_ty(op, words);
        self.known.insert(key, id);

        id
    }

    /// Returns a type that differs from all others, so that it can have its own
    /// decorations.
    pub fn new_ty(&mut self, op: Spv, words: &[u32]) -> Id {
        let id = self.id();
        begin(&mut self.globals, op, words.len() + 1);
        self.globals.push(id);
        self.globals.extend_from_slice(words);

        id
    }

    pub fn pointer(&mut self, class: Class, to: Id) -> Id {
        self.ty(Spv::TypePointer, &[class as u32, to])
    }

    /// Returns a constant with the given words.
    pub fn constant(&mut self, op: Spv, ty: Id, words: &[u32]) -> Id {
        let mut all = [ty, 0, 0];
        all[1..=words.len()].copy_from_slice(words);
        let key = key(op, &all[..=words.len()]);

        if let Some(&id) = self.known.get(&key) {
            return id;
        }

        let id = self.global(op, ty, words);
        self.known.insert(key, id);

        id
    }

    /// Adds a global value that is not shared.
    pub fn global(&mut self, op: Spv, ty: Id, words: &[u32]) -> Id {
        let id = self.id();
        typed(&mut self.globals, op, ty, id, words);

        id
    }

    /// Adds a variable outside of the function.
    pub fn variable(&mut self, class: Class, ty: Id) -> Id {
        let ptr = self.pointer(class, ty);
        let id = self.global(Spv::Variable, ptr, &[class as u32]);
        self.interface.push(id);

        id
    }

    /// Adds a variable of the function.
    pub fn local(&mut self, ty: Id) -> Id {
        let ptr = self.pointer(Class::Function, ty);
        let id = self.id();
        let words = [Class::Function as u32];
        typed(&mut self.locals, Spv::Variable, ptr, id, &words);

        id
    }

    /// Appends an instruction with a result to the body.
    pub fn op(&mut self, op: Spv, ty: Id, words: &[u32]) -> Id {
        let id = self.id();
        typed(&mut self.body, op, ty, id, words);

        id
    }

    /// Appends an instruction with a result to the start of the kernel.
    pub fn early(&mut self, op: Spv, ty: Id, words: &[u32]) -> Id {
        let id = self.id();
        typed(&mut self.start, op, ty, id, words);

        id
    }

    /// Writes to memory at the start of the kernel.
    pub fn early_store(&mut self, ptr: Id, value: Id) {
        write(&mut self.start, Spv::Store, &[ptr, value]);
    }

    /// Appends an instruction without a result.
    pub fn plain(&mut self, op: Spv, words: &[u32]) {
        write(&mut self.body, op, words);
    }

    pub fn glsl(&mut self, op: Glsl, ty: Id, args: &[Id]) -> Id {
        let id = self.id();
        begin(&mut self.body, Spv::ExtInst, args.len() + 4);
        self.body.extend([ty, id, GLSL, op as u32]);
        self.body.extend_from_slice(args);

        id
    }

    /// Joins the sections.
    pub fn finish(mut self) -> Vec<u32> {
        const VERSION: u32 = 0x0001_0600;
        const COMPUTE: u32 = 5;
        const PHYSICAL_ADDRESSES: u32 = 5348;
        const VULKAN_MODEL: u32 = 3;

        let void = self.ty(Spv::TypeVoid, &[]);
        let signature = self.ty(Spv::TypeFunction, &[void]);
        let mut out = vec![0x0723_0203, VERSION, 0, self.next, 0];

        for &c in &self.capabilities {
            write(&mut out, Spv::Capability, &[c as u32]);
        }

        out.extend_from_slice(&self.extensions);
        let mut import = vec![GLSL];
        import.extend(text("GLSL.std.450"));
        write(&mut out, Spv::ExtInstImport, &import);
        write(
            &mut out,
            Spv::MemoryModel,
            &[PHYSICAL_ADDRESSES, VULKAN_MODEL],
        );

        let mut words = vec![COMPUTE, MAIN];
        words.extend(text("main"));
        words.extend_from_slice(&self.interface);
        write(&mut out, Spv::EntryPoint, &words);

        for section in [&self.modes, &self.decorations, &self.globals] {
            out.extend_from_slice(section);
        }

        write(&mut out, Spv::Function, &[void, MAIN, 0, signature]);
        write(&mut out, Spv::Label, &[ENTRY]);

        out.extend_from_slice(&self.locals);
        out.extend_from_slice(&self.start);
        out.extend_from_slice(&self.body);

        write(&mut out, Spv::Return, &[]);
        write(&mut out, Spv::FunctionEnd, &[]);

        out
    }
}

fn key(op: Spv, words: &[u32]) -> [u32; 4] {
    // The number of words tells a missing one from a zero.
    let mut out = [op as u32 | (words.len() as u32) << 16, 0, 0, 0];
    out[1..=words.len()].copy_from_slice(words);

    out
}

fn begin(to: &mut Vec<u32>, op: Spv, operands: usize) {
    to.push((operands as u32 + 1) << 16 | op as u32);
}

fn write(to: &mut Vec<u32>, op: Spv, words: &[u32]) {
    begin(to, op, words.len());
    to.extend_from_slice(words);
}

fn typed(to: &mut Vec<u32>, op: Spv, ty: Id, id: Id, words: &[u32]) {
    begin(to, op, words.len() + 2);
    to.extend([ty, id]);
    to.extend_from_slice(words);
}

/// Returns a string as words, with a zero at the end.
fn text(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.resize(s.len() / 4 * 4 + 4, 0);

    let (words, _) = bytes.as_chunks();

    words.iter().map(|&w| u32::from_le_bytes(w)).collect()
}

/// Lists the instructions of a module, one in each line. Operands are numbers,
/// since only the grammar of SPIR-V tells ids from other words.
pub(crate) fn list(words: &[u32]) -> String {
    let mut out = String::new();
    let mut rest = &words[5..];

    while let Some(&first) = rest.first() {
        let (len, code) = ((first >> 16) as usize, first as u16);
        let mut args = &rest[1..len];
        let known = FORMS.iter().find(|f| f.0 == code);
        let &(_, name, form) = known.expect("only known instructions are written");

        let taken = match form {
            Form::Plain => 0,
            Form::Defines => 1,
            Form::Typed => 2,
        };

        if taken > 0 {
            write!(out, "%{} = ", args[taken - 1]).expect("strings grow");
        }

        write!(out, "Op{name}").expect("strings grow");

        if form == Form::Typed {
            write!(out, " %{}", args[0]).expect("strings grow");
        }

        args = &args[taken..];

        for arg in args {
            write!(out, " {arg}").expect("strings grow");
        }

        out.push('\n');

        rest = &rest[len..];
    }

    out
}
