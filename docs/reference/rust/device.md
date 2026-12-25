# yo-device

The contract between Yo and its devices. It does not depend on any backend.

- `Device` is the trait that a backend implements: memory (`alloc`, `free`, `write`, `read`), `compile`,
  `launch` and `sync`. See [Writing a backend](../../rust/backend.md).
- `Caps` describes what a device can do: its `Kind`, vector width, thread limits, shared memory and the
  types it has. The optimizer lowers kernels to these.
- `Level` is the amount of optimization: `None`, `Balanced` and `Max`.
- `Code` is compiled code, with `text` and `bytes`. `Mem` is memory with its address and size.
- `cache` returns the folder where Yo keeps what it stores between runs.
- `Error` and `Result` are the error type of devices.
