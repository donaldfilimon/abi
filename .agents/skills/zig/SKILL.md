---
name: zig
description: Start here for any Zig work on this Mac. Lists constructs the master toolchain removed and routes to the global zig-* skills for the build system, testing, C interop, cross-compiling and debugging. Load this before writing Zig from memory, because the installed toolchain is master and has removed constructs that every tutorial and every model still teaches.
---

# Zig on this Mac

The installed toolchain is a **master** build managed by zvm, not a release. Run
`zig version`, and read the project's `build.zig.zon` pin. The table below was measured
on `0.18.0-dev.120`; recompile a line before relying on it.

## Read this before writing a line of Zig

Master has **removed** constructs that pretraining, tutorials, and Stack Overflow
all still teach. These are compiler errors, not warnings, and each was confirmed
by compiling on this machine:

| You will reach for | It gives | Use instead |
|---|---|---|
| `@cImport` / `@cInclude` | `invalid builtin function` | `zig translate-c`, or `b.addTranslateC` |
| `@Type(...)` | `invalid builtin function` | `@Int`, `@Struct`, `@Enum`, `@Union`, `@Fn`, `@Pointer`, `@Tuple` |
| `errdefer \|err\|` | `expected block or expression, found '\|'` | plain `errdefer`, destructure in a wrapper |
| `callconv(.C)` | `no member named 'C'` | `callconv(.c)` |
| `std.heap.GeneralPurposeAllocator` | `no member named` | `std.heap.SafeAllocator` |
| `std.io.getStdOut()` | gone | `Io.File.Writer` off `init.io` |
| `std.fs.cwd()` | `no member named 'cwd'` | `Io.Dir.cwd()` |
| `ArrayList(T).init(gpa)` | gone | `ArrayList` is unmanaged; pass the allocator per call |
| `@typeInfo(S).Struct.fields` | gone | `.@"struct"` with `field_names` / `field_types` |
| `std.meta.fields` | `@compileError` | the parallel arrays above |

`std.builtin` is a deprecated alias for `std.lang`, and `std.fs` is a 21-line
shim. If a Zig answer feels familiar, that is a reason to check it, not to trust
it.

## Two authorities, and they answer different questions

**Compiling proves removal. The langref proves deprecation.** `@intFromEnum`
compiles and passes today while `~/.zvm/master/doc/langref.html` says
"Deprecated. Use @backingInt or @bitCast instead", so a green test is not
evidence a construct is current. The langref ships with the toolchain and its
version stamp matches `zig version` exactly. Read both.

Never answer a Zig question from memory. Read
`lib/std/` beside the active toolchain (`zig env` prints it), then compile the answer in
a scratch folder.

## Where to go

Global skills, loaded by name: `zig-build-system`, `zig-testing`, `zig-cinterop`,
`zig-cross`, `zig-debugging`. For anything else, read the standard library source and
the langref that ship with the toolchain.

## False greens seen on this toolchain

A `--test-filter` matching nothing prints `All 0 tests passed` and exits 0. A
leaking test prints `OK` on its own line and fails only in the summary. Zig
analysis is lazy, so a snippet nothing references can compile without being
checked: give every test an explicit driver. And `cmd | tail` reports tail's exit
status, not the command's, which has manufactured false green claims here before.

## Projects using Zig here

`~/sources/repos/baseos` and `~/sources/repos/cell-lang`. Read each one's `AGENTS.md`
and `build.zig` options before passing a `-D` flag; `-Dswift=false` belongs to
cell-lang only.
