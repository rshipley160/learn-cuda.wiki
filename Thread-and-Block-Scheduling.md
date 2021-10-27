[Previous: Performance Experiment On GPU vs Off GPU Bandwidth](wiki/Performance-Experiment:-On-GPU-vs-Off-GPU-Bandwidth)

## Warps

You should be able to recall from the [CUDA Basics](Basic-CUDA-Syntax) tutorial that each thread represents the work done by a single execution core.  
In that article and the preceding one about the architecture of the GPU, the ideas of threads and execution cores are slightly oversimplified and give the impression that each thread can be individually controlled and thus that execution cores operate entirely independently of one another, but this is not the case.  

Instead, execution cores and threads are executed in groups called _warps_. Warps typically consist of 32 execution cores / threads, all of which are operated in perfect synchronization with one another, in _lockstep_. Threads within a warp all follow the same instructions, even if you were to write a kernel which omits certain threads (which we will learn to do shortly), the omission only impacts memory access instructions. Arithmetic and other functional operations are run on all threads regardless of whether the threads actually need to run them or not.  

## Threads, Blocks, and Grids

In addition to automatically being grouped into warps by the hardware, you as the programmer can also logically organize collections of threads into groups called _blocks_. Blocks can have any number of threads in them, but the common convention is to use a factor of 32 as the block size, since blocks that use a number of threads not divisible by 32 will have underutilized warps in them.  

So far, our early GPU programs have only configured kernels to run with one-dimensional blocks, but CUDA kernels can be configured to run with two- or three-dimensional block sizes. The main factor that determines how many dimensions your kernel should be configured with is your problem's domain. Two-dimensional blocks are commonly used for linear algebra problems, because the two-dimensional thread indexing it creates naturally lines up with the row-column indexing of matrices from the problem domain, while one-dimensional configurations are suitable for simpler problems.

Similarly, grids can also contain blocks arranged in one-, two-, or three-dimensional patterns, as determined by the needs of the problem, but it can often makes sense for a kernel's grid and block configurations to have the same dimensionality.

## Thread Organization and Access Patterns

In this section, we are going to outline how to configure a kernel that has one, two, and three-dimensional block and grid configurations, as well as common patterns for organizing and uniquely identifying threads at each level of dimensionality.

### One-dimensional Kernels

Kernels that only have a single dimension for their blocks and threads are useful for operating on vectors / arrays as well as for general use. Even though you may not have thought of them as one-dimensional at the time, all of the kernels we have dealt with up to this point are one dimensional.

#### Configuring one-dimensional kernels

A one-dimensional kernel can be configured much like you are already used to: by simply providing a number for both the amount of blocks in the kernel grid and the number of threads per block:

```cuda
// kernelLaunch<<<blocksPerGrid, threadsPerBlock>>>();
mykernel<<<1, 32>>>() // This kernel has 1 block with 32 threads (i.e. 1 warp)
```

There is a limit on the number of threads that can go in each block that is dependent on the GPU itself. Modern GPUs typically allow blocks to contain hundreds of threads, with top-of-the-line datacenter NVIDIA GPUs like the A100 allowing 1024 threads per block. The amount of blocks in a grid, however, is not nearly as limited and can even surpass the amount of execution cores physically available on the device, in which case the blocks will be scheduled as soon as the compute hardware becomes free.  

#### Indexing one-dimensional kernels

To _index_, or uniquely identify, the threads running a kernel, we can use a number of kernel configuration attributes that are built in to each thread running the kernel.

- __threadIdx__ is a data structure that contains a thread's index along each axis within its block. 
- __blockDim__ contains the dimensions of each block along each of the axes.
- __blockIdx__ contains a block's index within the grid along each axis.
- __gridDim__ contains the number of blocks in the grid in each direction.

Using these four attributes which are available within every thread, we can assign every thread a unique identifier and use these to regulate access to critical sections of the kernel that should not be accessed by all threads.

Let's look at each of these four values using a simple one-dimensional kernel that contains only 2 blocks, each with 4 threads:

<p align="center">
<img src="https://github.com/rshipley160/learn-cuda-images/blob/main/Thread%20and%20Block%20Scheduling/1D%20Configuration.png" height="400px"/>
</p>

In one-dimensional kernels, each of our kernel configuration attributes only have data for a single axis, which is the x-axis by default. Thus, when accessing each of the attributes, we will be accessing the `.x` value stored in each one.  

In the image above, we can see all of the attributes for the kernel launched with `myKernel<<<2,4>>>();`:
- `threadIdx.x` ranges from 0 to 3, depending on each thread's position in its block. Thread ID values stop at 3 for this kernel because thread indexing starts at 0 at the beginning of each block, and there are only 4 threads in each block
- `blockDim.x` is 4 since there are 4 threads per block
- `blockIdx.x` starts at 0 and counts up to `gridDim.x - 1`. In this case there are only two blocks, so 1 is the highest block index
- `gridDim.x` is 2 since there are 2 blocks in the grid  

### Producing a unique identifier in 1D kernels

In one-dimensional kernels, producing a unique ID for each thread is relatively simple: all we are really trying to do is sum the number of threads along the x-axis prior to the thread we are indexing, which we can do using the formula: `uniqueID = blockDim.x * blockIdx.x + threadIdx.x`

If you are having trouble coming around to why this formula works, consider the visual example for thread with `threadIdx = 2` and `blockIdx = 1`:

<p align="center">
<img src="https://github.com/rshipley160/learn-cuda-images/blob/main/Thread%20and%20Block%20Scheduling/1D%20Indexing.png" height="400px"/>
</p>

The purple block represents the sum of 4 threads that results from multiplying `blockIdx.x` (1) by `blockDim.x` (4), and the blue block represents the addition of `threadIdx.x` (2) to the sum, which produces the unique identifier 6. This is the same value you would get by simply counting up the threads starting at 0.