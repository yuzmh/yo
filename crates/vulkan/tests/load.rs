//! Shaders by hand: what they get, how they are ordered, and what is refused.

mod run;

use std::{any::Any, process::Command};

use run::{Rng, compare, device, interpret, launch, place};
use yo_device::{Code, Device, Lang, Source};
use yo_opt::{Level, optimize};
use yo_vulkan::{Kernel, Vulkan};
use yo_yl::{Access, Builder, Func, Inst, Op, Param, Scalar, Ty};

/// Stores `x[i] * by + i` in `y` for all elements.
const STEP: &str = r"
struct Args { uint3 grid; uint none; uint64_t x, y; int by; [[vk::offset(40)]] uint n; };
[[vk::push_constant]] Args args;

[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= args.n)
        return;

    int x = vk::RawBufferLoad<int>(args.x + 4 * id.x);
    vk::RawBufferStore<int>(args.y + 4 * id.x, x * args.by + int(id.x));
}";

const FILL: &str = r"
#version 460
#extension GL_EXT_buffer_reference : require
layout(local_size_x = 8) in;
layout(buffer_reference) buffer Out { uint at[]; };
layout(push_constant) uniform Args { uvec4 grid; Out to; };

void main() { to.at[gl_GlobalInvocationID.x] = gl_NumWorkGroups.x + grid.x; }";

/// Reads all arguments from the buffer that their address leads to.
const MANY: &str = r"
struct Args { uint4 grid; uint64_t all; };
[[vk::push_constant]] Args args;

[numthreads(1, 1, 1)]
void main() {
    uint sum = 0;
    for (uint k = 0; k < 40; k++)
        sum = sum * 3 + vk::RawBufferLoad<uint>(args.all + 8 + 8 * k);
    vk::RawBufferStore<uint>(vk::RawBufferLoad<uint64_t>(args.all), sum);
}";

fn has(tool: &str) -> bool {
    let found = Command::new(tool).arg("--version").output().is_ok();
    if !found {
        println!("skipped, as {tool} is not installed");
    }

    found
}

fn source<'a>(lang: Lang, code: &'a [u8], params: &'a [Param]) -> Source<'a> {
    Source {
        name: "own",
        lang,
        code,
        params,
        subgroup: 0,
    }
}

fn bytes(words: &[i32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Loads code that has to be refused, and returns why.
fn refused(device: &Vulkan, source: &Source<'_>) -> String {
    match device.load(source) {
        Ok(_) => panic!("it was accepted"),
        Err(e) => e.to_string(),
    }
}

/// The parameters of `STEP`.
fn step_params() -> [Param; 4] {
    [
        Param::ptr("x", Scalar::I32, Access::Read),
        Param::ptr("y", Scalar::I32, Access::Write),
        Param::scalar("by", Scalar::I32),
        Param::scalar("n", Scalar::I32),
    ]
}

/// A kernel of Yo that does what `STEP` does.
fn step() -> Func {
    let mut b = Builder::new("step");
    let [x, y, by, _] = step_params().map(|p| b.param(p));
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let v = b.binary(Op::Mul, v, by);
    let v = b.binary(Op::Add, v, i);
    b.store(y, i, v);

    b.finish()
}

#[test]
fn hlsl_and_kernels_wait_for_each_other() {
    let Some(device) = device() else { return };
    if !has("dxc") {
        return;
    }

    let params = step_params();
    let own = source(Lang::Hlsl, STEP.as_bytes(), &params);
    let own = device.load(&own).unwrap_or_else(|e| panic!("{e}"));
    let ours = device.compile(&step()).unwrap();
    assert!(own.bytes() > 100 && own.text().contains("EntryPoint"));

    let n = 1000;
    let bufs = [(); 2].map(|()| device.alloc(n * 4).unwrap());
    let mut want = vec![1_i32; n];
    device.write(bufs[0], 0, &bytes(&want)).unwrap();

    for k in 0..400 {
        let (from, to) = (bufs[k % 2].addr, bufs[1 - k % 2].addr);
        let args = [from, to, 3, n as u64];

        if k % 3 == 0 {
            device.launch(&*ours, [n as u32, 1, 1], &args).unwrap();
        } else {
            let groups = (n as u32).div_ceil(16);
            device.launch(&*own, [groups, 1, 1], &args).unwrap();
        }

        for (i, v) in want.iter_mut().enumerate() {
            *v = v.wrapping_mul(3).wrapping_add(i as i32);
        }
    }

    let mut out = vec![0; n * 4];
    device.read(bufs[0], 0, &mut out).unwrap();
    assert!(out == bytes(&want));
}

#[test]
fn glsl_gets_the_grid() {
    let Some(device) = device() else { return };
    if !has("glslc") {
        return;
    }

    let params = [Param::ptr("to", Scalar::I32, Access::Write)];
    let code = source(Lang::Glsl, FILL.as_bytes(), &params);
    let code = device.load(&code).unwrap_or_else(|e| panic!("{e}"));

    let out = launch(device, &*code, [5, 1, 1], &[vec![0; 160]], &[]);
    assert!(out[0] == bytes(&[10; 40]));
}

#[test]
fn many_arguments_come_from_a_buffer() {
    let Some(device) = device() else { return };
    if !has("dxc") {
        return;
    }

    let mut params = vec![Param::ptr("to", Scalar::I32, Access::Write)];
    params.extend((0..40).map(|_| Param::scalar("n", Scalar::I32)));
    let code = source(Lang::Hlsl, MANY.as_bytes(), &params);
    let code = device.load(&code).unwrap_or_else(|e| panic!("{e}"));

    let numbers: Vec<u64> = (0..40).map(|k| k * k + 7).collect();
    let want = numbers
        .iter()
        .fold(0_u32, |sum, &n| sum.wrapping_mul(3).wrapping_add(n as u32));

    let out = launch(device, &*code, [1; 3], &[vec![0; 4]], &numbers);
    assert!(out[0] == want.to_le_bytes());
}

#[test]
fn wrong_shaders_are_errors() {
    let Some(device) = device() else { return };
    let params = [Param::ptr("to", Scalar::I32, Access::Write)];

    for code in [&b"no words"[..], &[0; 40], &[3, 2, 0x23, 7]] {
        let text = refused(device, &source(Lang::Spirv, code, &params));
        assert!(text.contains("own: not a module"), "{text}");
    }

    // The second instruction is longer than the module.
    let words = [
        0x0723_0203,
        0x0001_0500,
        0,
        9,
        0,
        0x0002_0011,
        1,
        0x0009_0011,
    ];
    let text = refused(device, &source(Lang::Spirv, &bytes(&words), &params));
    assert!(text.contains("damaged"), "{text}");

    // Geometry is nothing for kernels.
    let words = [0x0723_0203, 0x0001_0500, 0, 9, 0, 0x0002_0011, 2];
    let text = refused(device, &source(Lang::Spirv, &bytes(&words), &params));
    assert!(text.contains("capability 2"), "{text}");

    if !has("dxc") {
        return;
    }

    let main = |size: &str, body: &str| {
        format!("RWByteAddressBuffer b;\n[numthreads({size})] void main() {{ {body} }}")
    };
    let hlsl = |text: &str| refused(device, &source(Lang::Hlsl, text.as_bytes(), &params));

    let text = hlsl(&main("1, 1, 1", "int x = nothing;"));
    assert!(text.contains("dxc") && text.contains("nothing"), "{text}");

    let text = hlsl(&main("1, 1, 1", "b.Store(0, 1);"));
    assert!(text.contains("bindings"), "{text}");

    let own = main("48, 1, 1", "");
    let own = Source {
        subgroup: 64,
        ..source(Lang::Hlsl, own.as_bytes(), &params)
    };
    let text = refused(device, &own);
    assert!(text.contains("subgroups of 64"), "{text}");
}

/// The words of a module are a shader like any other.
#[test]
fn modules_are_shaders() {
    let Some(device) = device() else { return };
    let code = device.compile(&double()).unwrap();
    let kernel = (&*code as &dyn Any).downcast_ref::<Kernel>().expect("ours");
    let words: Vec<u8> = kernel
        .words()
        .iter()
        .flat_map(|w| w.to_ne_bytes())
        .collect();

    let params = [Param::ptr("x", Scalar::I32, Access::ReadWrite)];
    let own = device.load(&source(Lang::Spirv, &words, &params)).unwrap();
    let out = launch(device, &*own, [3, 1, 1], &[bytes(&[5, 6, 7, 8])], &[]);

    assert!(out[0] == bytes(&[10, 12, 14, 8]));
}

/// A kernel whose groups have two threads, so that its module states their size.
fn double() -> Func {
    let mut b = Builder::new("double");
    b.func_mut().threads = 2;
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let i = b.group_id(0);
    let first = b.push(Inst::new(Op::LocalId, Ty::I32, &[]));
    let zero = b.int(Ty::I32, 0);
    let mask = b.binary(Op::Eq, first, zero);
    let v = b.load(Ty::I32, x, i);
    let v = b.binary(Op::Add, v, v);
    b.store_mask(x, i, v, mask);

    b.finish()
}

#[test]
fn text_is_no_option() {
    let Some(device) = device() else { return };
    if !has("dxc") {
        return;
    }

    // The code only ever stands in a file, and the name nowhere.
    let own = Source {
        name: "-Fo /; $(false) `false`",
        ..source(Lang::Hlsl, b"-help", &[])
    };
    let text = refused(device, &own);
    assert!(text.contains("error"), "{text}");
}

/// Stores numbers that follow from the place in the grid. Each point has a tile.
fn places(tile: u32) -> Func {
    let mut b = Builder::new("places");
    let to = b.param(Param::ptr("to", Scalar::I32, Access::ReadWrite));

    let [x, y, z] = [0, 1, 2].map(|k| b.group_id(k));
    let [w, h, _] = [0, 1, 2].map(|k| b.grid(k));

    let at = b.binary(Op::Mul, z, h);
    let at = b.binary(Op::Add, at, y);
    let at = b.binary(Op::Mul, at, w);
    let at = b.binary(Op::Add, at, x);

    let t = b.tile(Scalar::I32, &[tile]);
    let [at, x] = [at, x].map(|v| b.splat(v, t));
    let count = b.int(t, i64::from(tile));
    let lane = b.iota(t);
    let at = b.binary(Op::Mul, at, count);
    let at = b.binary(Op::Add, at, lane);

    let three = b.int(t, 3);
    let v = b.binary(Op::Mul, at, three);
    let v = b.binary(Op::Add, v, x);
    b.store(to, at, v);

    b.finish()
}

#[test]
fn large_grids_take_several_dispatches() {
    let Some(place) = place() else { return };
    let mut device = Vulkan::open(place).expect("the device is listed");

    device.limit_groups([3, 2, 1]);

    for (tile, grid) in [
        (1, [1500, 1, 1]),
        (1, [65, 33, 5]),
        (64, [17, 5, 3]),
        (64, [3, 2, 1]),
    ] {
        let f = places(tile);
        let count = grid.iter().product::<u32>() * tile;
        compare(&device, &f, grid, &[vec![0; count as usize * 4]], &[]);
    }

    let (f, _) = optimize(&places(64), device.caps(), Level::Balanced).unwrap();
    let code: Box<dyn Code> = device.compile(&f).unwrap();
    let mem = device.alloc(256).unwrap();

    for groups in [1 << 30, 1 << 31, u32::MAX] {
        let all = device.launch(&*code, [groups, 1, 1], &[mem.addr]);
        assert!(all.unwrap_err().to_string().contains("larger than"));
    }
}

#[test]
fn the_clock_counts() {
    let Some(device) = device() else { return };
    let mem = Rng(7).bytes(4000);
    let f = step();
    let code = device.compile(&f).unwrap();

    let bufs = [(); 2].map(|()| device.alloc(4000).unwrap());
    device.write(bufs[0], 0, &mem).unwrap();
    let args = [bufs[0].addr, bufs[1].addr, 5, 0];
    let time = device.time(&*code, [1000, 1, 1], &args, 100).unwrap();
    assert!((1e-9..1e-2).contains(&time), "{time} s");

    let mut out = vec![0; 4000];
    device.read(bufs[1], 0, &mut out).unwrap();
    let want = interpret(&f, [1000, 1, 1], &[mem, vec![0; 4000]], &args[2..]);
    assert!(out == want[1]);
}
