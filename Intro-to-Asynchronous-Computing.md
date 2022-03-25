[Previous: Matrix Multiplication](https://github.com/rshipley160/learn-cuda/wiki/Matrix-Multiplication)

So far, all of the GPU kernels we have run have been _synchronous_ to one another, meaning that if we were to launch three kernels in a row, they would all be completed sequentially, one after the other until the entire set of tasks that have been sent to the GPU have been completed.

_Asynchronous_ programs do not have such restrictions. When we launch kernels _asynchronously_, they do not have to wait on one another to complete and can run in parallel with one another. Another __very effective__ use of concurrent GPU usage is asynchronous memory transfer, which is covered in more detail in a [later article](https://github.com/rshipley160/learn-cuda/wiki/Asynchronous-Memory-Transfers).

<p align="center">
<img src="https://github.com/rshipley160/learn-cuda-images/blob/main/Intro%20to%20Asynchronous%20Computing/sync-vs-async.png" height="400px"/>
</p>

You can see this very clearly in the image above: in the synchronous diagram (left) the GPU completes both kernels sequentially, while in the asynchronous diagram (right) the GPU work is split between two separate _streams_ of execution, and the program can complete much sooner as a result.

## Risks of Asynchronous Execution

One significant disadvantage of using asynchronous methods is that the possibility of a _race condition_ is introduced. Race conditions occur when two or more processes are operating in parallel on a shared resource and the order in which the processes affect the resource can vary between runs of the program, meaning that there is no way to know in advance the order in which the resource could be modified.  
Specifically, race conditions on shared memory give rise to _data hazards_ which are risks that data will be accessed improperly with respect to how it was intended to be accessed and can produce incorrect values as a result. The three data hazards are:
- Write after write, meaning that a single value can be updated in the wrong order (i.e. task 1 updates memory after task 2 when it's supposed to be before)  
- Write after read, meaning that a value was supposed to be read after a write, but happens before it instead  
- Read after write, meaning that a read was supposed to happen before an update, but happens after  

To avoid race conditions and data hazards, asynchronous processes can be synchronized with one another at certain points in a program to ensure accesses to shared resources happen in the correct order.

[Next: CUDA Streams](https://github.com/rshipley160/learn-cuda/wiki/CUDA-Streams)