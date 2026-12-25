//! From kernels to files that a card loads, without a card.
//!
//! Tests that need ROCm say so and pass without it.

#![allow(dead_code, reason = "nothing here opens a card")]

#[path = "../src/card.rs"]
mod card;
#[path = "../src/chip.rs"]
mod chip;
#[path = "../src/code.rs"]
mod code;
#[path = "../src/heap.rs"]
mod heap;
#[path = "../src/hip.rs"]
mod hip;
#[path = "../src/link.rs"]
mod link;
#[path = "../src/load.rs"]
mod load;
#[path = "../src/ring.rs"]
mod ring;
#[path = "../src/unit.rs"]
mod unit;

use std::thread;

use chip::Chip;
use code::Compiler;
use hip::Hip;
use link::Linker;
use llvr::FileType;
use load::Library;
use yo_device::Level;
use yo_yl::{Access, Builder, Func, Op, Param, Scalar, Ty};

#[test]
fn missing_libraries_are_errors() {
    let e = Library::open(&["libyo-nothing.so.1", "libyo-nothing.so"]);

    assert!(e.is_err_and(|e| !e.0.is_empty()));
}

/// The library is only opened, and no function of it is called.
#[test]
fn every_function_exists() {
    match Hip::find() {
        Ok(_) => {}
        Err(e) if e.0.contains("this version") => panic!("{e}"),
        Err(e) => println!("skipped: {e}"),
    }
}

#[test]
fn names_tell_features() {
    let read = |id: &str| {
        let chip = Chip::new(id).unwrap();
        (chip.cpu().to_string(), chip.features())
    };
    let pair = |cpu: &str, features: &str| (cpu.to_string(), features.to_string());

    assert_eq!(read("gfx803"), pair("gfx803", "+wavefrontsize64"));
    assert_eq!(read("gfx1032"), pair("gfx1032", "+wavefrontsize32"));
    assert_eq!(read("gfx1201"), pair("gfx1201", "+wavefrontsize32"));
    assert_eq!(
        read("gfx90a:sramecc+:xnack-"),
        pair("gfx90a", "+wavefrontsize64,+sramecc,-xnack")
    );
}

#[test]
fn other_names_are_refused() {
    for id in [
        "",
        "gfx",
        "gfx1",
        "gfx10",
        "x86-64",
        "gfxéé1",
        "gfx10-3-generic",
    ] {
        assert!(Chip::new(id).is_none(), "{id}");
    }
}

/// Adds a number to each element.
fn add() -> Func {
    let mut b = Builder::new("add");
    let x = b.param(Param::ptr("x", Scalar::I32, Access::ReadWrite));
    let c = b.param(Param::scalar("c", Scalar::I32));
    let i = b.group_id(0);
    let v = b.load(Ty::I32, x, i);
    let v = b.binary(Op::Add, v, c);
    b.store(x, i, v);

    b.finish()
}

/// Returns a compiler, or `None` if there is no linker or LLVM has no such cards.
fn compiler(id: &str) -> Option<Compiler> {
    let chip = Chip::new(id).unwrap();
    let out = Linker::open().and_then(|_| Compiler::new(chip, None, Level::Balanced));

    out.inspect_err(|e| println!("skipped: {e}")).ok()
}

/// Returns the number of two bytes in a file.
fn half(file: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([file[at], file[at + 1]])
}

#[test]
fn objects_become_shared() {
    for id in ["gfx1032", "gfx90a:sramecc+:xnack-", "gfx906", "gfx1100"] {
        let Some(compiler) = compiler(id) else { return };
        let object = compiler.generate(&add(), FileType::Object).unwrap();
        let image = compiler.image(&add()).unwrap();

        // The type is at 16: 1 for relocatable files, and 3 for shared ones.
        assert_eq!((half(&object, 16), half(&image, 16)), (1, 3), "{id}");
        // The flags at 48 tell the chip and its settings.
        assert_eq!(object[48..52], image[48..52], "{id}");

        let name = b"yo_entry.kd\0";
        assert!(image.windows(name.len()).any(|w| w == name), "{id}");
    }
}

#[test]
fn wrong_objects_are_errors() {
    let Ok(linker) = Linker::open() else { return };

    assert!(linker.link(b"nothing", "gfx1032").is_err());
    assert!(linker.link(&[], "gfx1032").is_err());
    assert!(linker.link(b"nothing", "gfx1").is_err());
}

/// The linker has an LLVM of its own, which must not meet the one of Yo.
#[test]
fn threads_compile_and_link_at_once() {
    let Some(compiler) = compiler("gfx1032") else {
        return;
    };
    let want = compiler.image(&add()).unwrap();

    thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..10 {
                    assert_eq!(compiler.image(&add()).unwrap(), want);
                }
            });
        }
    });
}

#[test]
fn text_is_assembly() {
    let Some(compiler) = compiler("gfx1032") else {
        return;
    };
    let text = compiler.generate(&add(), FileType::Asm).unwrap();

    assert!(String::from_utf8_lossy(&text).contains("s_endpgm"));
}
