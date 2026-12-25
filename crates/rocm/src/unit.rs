//! Kernels for tests, until `yo-llvm` writes code for GPUs.

use llvr::{Context, Module, TargetMachine, ir};
use yo_device::{Error, Result};
use yo_yl::Func;

/// How grid points are spread over threads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Group {
    /// A grid point is a block of so many threads.
    Fixed(u32),

    /// A grid point is a thread, and a block has at most so many.
    Free(u32),
}

/// Returns how the grid points of a kernel are spread.
pub fn group(f: &Func) -> Group {
    if f.threads > 1 {
        Group::Fixed(f.threads)
    } else {
        Group::Free(256)
    }
}

/// Returns the kernel with the name of a function, which has to be `add` or `empty`.
pub fn gpu<'c>(ctx: &'c Context, f: &Func, machine: &TargetMachine) -> Result<Module<'c>> {
    let (args, body) = match f.name.as_str() {
        "empty" => ("", "  ret void\n"),
        "add" => ("i64 %p, i64 %c, ", ADD),
        name => return Err(Error::new(format!("no GPU code for `{name}` yet"))),
    };
    let text = format!(
        "declare i32 @llvm.amdgcn.workgroup.id.x()\n\
         declare i32 @llvm.amdgcn.workitem.id.x()\n\
         define amdgpu_kernel void @yo_entry({args}[3 x i32] %grid, [3 x i32] %block) #0 {{\n\
         {body}}}\n\
         attributes #0 = {{ \"amdgpu-flat-work-group-size\"=\"1,256\" }}\n"
    );

    let wrong = |e: llvr::Error| Error::new(format!("LLVM: {e}"));
    let mut module = ir::parse(ctx, &text).map_err(wrong)?;
    module.set_triple(&machine.triple());
    machine.layout().apply(&mut module);

    Ok(module)
}

/// Adds a number to each element of a row.
const ADD: &str = "\
  %group = call i32 @llvm.amdgcn.workgroup.id.x()
  %item = call i32 @llvm.amdgcn.workitem.id.x()
  %width = extractvalue [3 x i32] %block, 0
  %end = extractvalue [3 x i32] %grid, 0
  %first = mul i32 %group, %width
  %x = add i32 %first, %item
  %in = icmp ult i32 %x, %end
  br i1 %in, label %run, label %done
run:
  %base = inttoptr i64 %p to ptr addrspace(1)
  %at = getelementptr i32, ptr addrspace(1) %base, i32 %x
  %old = load i32, ptr addrspace(1) %at
  %n = trunc i64 %c to i32
  %new = add i32 %old, %n
  store i32 %new, ptr addrspace(1) %at
  br label %done
done:
  ret void
";
