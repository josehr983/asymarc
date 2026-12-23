# WSL2 notes

asymarc was developed and measured on Windows 11 with WSL2 and Ubuntu 26.04. These are the problems we met there with two or more Intel GPUs, and what the scripts do about each one. Native Linux should need none of this, but it has not been tested.

## Setting up Windows

1. Install the current Intel Arc driver **in Windows**. WSL uses it; do not install a kernel driver inside Ubuntu.
2. In PowerShell: `wsl --install -d Ubuntu-26.04`
3. Create the file `C:\Users\YOU\.wslconfig` with this, and run `wsl --shutdown`:

   ```ini
   [general]
   instanceIdleTimeout=-1

   [wsl2]
   memory=7GB
   swap=4GB
   vmIdleTimeout=-1

   [experimental]
   autoMemoryReclaim=dropcache
   ```

   Without the two timeouts, WSL stops the server a while after you close the terminal. With 16 GB of RAM, do not give WSL more than 7 or 8: Windows also needs memory of its own for every buffer on the cards.
4. Keep a paging file. Windows counts GPU memory against RAM plus paging file, and with both cards full that is about 35 GB. With 16 GB of RAM, let Windows manage it, on a disk with 40 GB free.

Clone the repository inside Linux (`~/asymarc`), not under `/mnt/c`: reading there is far slower.

## What the scripts set, and why

| | Problem | Answer |
|---|---|---|
| `ForcePreferredAllocationMethod=0` | Host memory that two GPUs share cannot be allocated: the driver aborts | The driver takes ordinary memory and registers it on each GPU |
| `EnableDirectSubmission=1` | Each kernel launch goes through Windows, and a step has hundreds | Launches go straight to the card |
| Keep-alive, in the engine | After about two minutes without work Windows empties a card's memory. The next request brings everything back, takes more than the two seconds Windows allows, and Windows resets the GPU | An empty kernel on each card every ten seconds |
| `build/dxg_reserve.so` | With three GPUs or more (**the integrated one counts**), allocations of more than 256 MB fail or land on the wrong card | See below |
| A driver of its own, 26.44 | Kernels compiled with one version of Intel's compute runtime and run on another gave wrong results | Compiled and run with the same one, unpacked in your home folder. The one that Ubuntu has is not used |

### Three GPUs

This is [intel/compute-runtime#1032](https://github.com/intel/compute-runtime/issues/1032). To reserve GPU addresses, the driver names the GPU by its *paging queue*, an obsolete field that shares its place with the adapter. Both kinds of handle are small numbers, and with three GPUs the first paging queue has the same number as the third adapter. The request then fails, or reserves addresses on another card.

`wsl/dxg_reserve.c` is a small library loaded before the driver (`LD_PRELOAD`). It remembers which adapter each paging queue belongs to and puts the adapter in the request, as Microsoft's interface asks. With fewer GPUs it changes nothing that matters. `DXG_RESERVE_LOG=1` shows every request it corrects.

## Problems

**The scripts do not find the GPUs.** Look at the end of `server.log`. If `ls /dev/dxg` finds nothing, WSL has no access to the GPU: update the driver in Windows and run `wsl --update` and `wsl --shutdown`.

**It worked and now it does not start.** Another program may have the memory of the cards; Task Manager shows it, under Performance. `wsl --shutdown` and starting again clears almost everything else.

**The wrong cards.** The order of the GPUs is Windows' own. Try another `ZE_AFFINITY_MASK`: with an integrated GPU the two cards can be `0,1`, `0,2` or `1,2`. The faster card goes first.

**Out of memory on the second card.** Its margin is small: a screen connected to it, or a browser that uses it, can take what is missing. Connect the screen to the integrated GPU or lower `GLIM_CTX`.
