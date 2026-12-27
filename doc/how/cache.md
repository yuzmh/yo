# The cache

A kernel is compiled once. After that, Yo finds the machine code in one of two places:

1. in the memory of the context;
2. on disk, in `$HOME/.yo`. This also works for later runs of the program, and for other
   programs.

## Keys

The name of a file is a hash of all that has an influence on the machine code:

- the kernel with all definitions that it calls, including the data of its constants;
- the device: the kind of the processor or GPU, its features, and the sizes of its caches;
- the source code of Yo itself, so that a new version never uses old files.

Names of the kernel are a part of it: definitions and axes are numbered in the order in which a
context makes them. So the same program finds its kernels again, as long as it builds them in the
same order.

## Files

The files are independent of each other, and the folder can be deleted at any time. Yo

- writes a file under another name first and then renames it, so that several processes can use the
  cache at once;
- checks the size and a checksum before it uses a file, and removes damaged ones;
- removes the files that were not used for the longest time when all together are larger than 512
  MiB.

Problems with the cache are not errors. The kernel is then compiled as if there were no cache.

The files contain code that will run. So Yo creates the folder for its user alone, and does not
use a folder that belongs to somebody else, or that others can write to.

## Settings

| Variable            | Effect                                                                     |
| ------------------- | -------------------------------------------------------------------------- |
| `YO_HOME=/folder` | use this folder instead of `$HOME/.yo`; its parent folder has to exist   |
| `YO_CACHE=0`      | do not use the disk                                                        |
| `YO_LOG=1`        | print whether each kernel was found on disk                                |

```sh
YO_LOG=1 ./first
```

prints a line for each kernel that is looked up on disk, with `missed` the first time and `found`
after that:

```text
yo: missed d52dff10b73e93815cba01107ccdfe2b
```
