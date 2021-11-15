[Previous: Common Parallel Applications-Matrix Multiplication](https://github.com/rshipley160/learn-cuda/wiki/Matrix-Multiplication)

So far, all of the programs we have written and the topics we have discussed have been in the context of _synchronous_ programs.  



_Synchronous_ programs are those in which each part of the program is completed sequentially, one after the other. When we launch a kernel or initiate a memory transfer on the GPU in a synchronous manner, the CPU waits for that process to complete before proceeding to the next part of the program.  

_Asynchronous_ programs do not have such restrictions. When we launch a kernel _asynchronously_ the CPU can continue to complete other work while the GPU runs the kernel, allowing for higher overall throughput. GPU memory transfers can also be asynchronous, allowing GPU kernels and CPU processing to occur while a memory transfer is taking place.

<p align="center">
<img src="https://github.com/rshipley160/learn-cuda-images/blob/main/Intro%20to%20Asynchronous%20Computing/sync-vs-async.png" height="400px"/>
</p>

You can see this very clearly in the image above: in the synchronous diagram (left) the CPU has to wait on the GPU kernel to complete before it can continue on to its other tasks, while the CPU in the asynchronous diagram (right) has no such restriction, and both tasks complete much sooner as a result.

## Risks of Asynchronous Execution

One significant disadvantage of using asynchronous methods is that the possibility of a _race condition_ is introduced. Race conditions occur when two or more processes are operating in parallel on a shared resource and the order in which the processes affect the resource can vary between runs of the program, meaning that there is no way to know in advance the order in which the resource could be modified.  
Specifically, race conditions on shared memory give rise to _data hazards_ which are risks that data will be accessed improperly with respect to how it was intended to be accessed and can produce incorrect values as a result. The three data hazards are:
- Write after write, meaning that a single value can be updated in the wrong order (i.e. task 1 updates memory after task 2 when it's supposed to be before)  
- Write after read, meaning that a value was supposed to be read after a write, but happens before it instead  
- Read after write, meaning that a read was supposed to happen before an update, but happens after  

To avoid race conditions and data hazards, asynchronous processes can be synchronized with one another at certain points in a program to ensure accesses to shared resources happen in the correct order.

In CUDA, asynchronous execution is made possible through streams, which we will introduce in the next article.

[Next: CUDA Streams](https://github.com/rshipley160/learn-cuda/wiki/CUDA-Streams)