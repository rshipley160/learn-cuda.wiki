[Previous: Common Parallel Applications-Matrix Multiplication](https://github.com/rshipley160/learn-cuda/wiki/Matrix-Multiplication)

So far, all of the programs we have written and the topics we have discussed have been in the context of _synchronous_ programs.  

<img src="https://github.com/rshipley160/learn-cuda-images/blob/cd18ac127b89892cda8941e33baedba734b96ba8/Intro%20to%20Asynchronous%20Computing/sync-vs-async.png" align="right" width="40%"/>

_Synchronous_ programs are those in which each part of the program is completed sequentially, one after the other. When we launch a kernel or initiate a memory transfer on the GPU in a synchronous manner, the CPU waits for that process to complete before proceeding to the next part of the program.  

_Asynchronous_ programs do not have such restrictions. When we launch a kernel _asynchronously_ the CPU can continue to complete other work while the GPU runs the kernel, allowing for higher overall throughput. GPU memory transfers can also be asynchronous, allowing GPU kernels and CPU processing to occur while a memory transfer is taking place.

You can see this very clearly in the image to the right: in the synchronous diagram (left) the CPU has to wait on the GPU kernel to complete before it can continue on to its other tasks, while the CPU in the asynchronous diagram (right) has no such restriction, and both tasks complete much sooner as a result.

In CUDA, asynchronous execution is made possible through streams, which we will introduce in the next article.

[Next: CUDA Streams](https://github.com/rshipley160/learn-cuda/wiki/CUDA-Streams)