# Local LLM Runtime

Experimental local inference runtime focused on treating NVMe SSD, RAM and accelerator memory as a coordinated hierarchy.

## Current milestone

**M0 — storage/memory prototype**

- Model represented as tensor records rather than one opaque allocation.
- Random-access tensor reads from local storage.
- Byte-budgeted RAM cache.
- Cache hit/miss and SSD I/O metrics.
- No inference engine yet.

The first research question is whether predictable tensor access plus asynchronous prefetching can reduce resident RAM requirements without making inference unusably slow.

## Architecture

```text
Model Store (SSD)
       |
       v
Tensor Store -> Memory Manager -> RAM Cache -> Compute Backend
                    |
                    +-> Prefetcher (next milestone)
```

## Design rule

The execution layer must never care whether a tensor currently resides on SSD, RAM, or accelerator memory. It requests a tensor from the memory manager; placement is a runtime concern.
