# What is parallel computing?
Put simply, **parallel computing** occurs when multiple computer actions are occurring at the same time. The devices performing the simultaneous actions can be individual execution units within CPUs or GPUs, the processors themselves, and even whole computers. The important part is that there is a division of work happening between the processing components that ultimately speeds up the rate at which the overall goal is achieved.  

For example, if we want to compute the dot product (or element-wise product) of two 16-element arrays, the **sequential** or single processor code might look something like:
```c
//Process all elements on a single processing unit
for (int i = 0; i < 16; i++) 
    outputArray[i] = firstArray[i] * secondArray[i];
```
This code fragment takes 16 time units because there are 16 elements, which are all being processed consecutively by the same processor.  
On the other hand, the pseudocode for a four processor parallel version of this task might look like:
```c
//Processor one task
for (int i = 0; i < 4; i++) 
    outputArray[i] = firstArray[i] * secondArray[i];

//Processor two task
for (int j = 4; j < 8; j++) 
    outputArray[j] = firstArray[j] * secondArray[j];

//Processor three task
for (int k = 8; k < 12; k++) 
    outputArray[k] = firstArray[k] * secondArray[k];

//Processor four task
for (int l = 12; l < 16; l++) 
    outputArray[l] = firstArray[l] * secondArray[l];
```
Each processor's individual task only takes 4 time units, thus the parallel program as a whole only takes 4 time units because all of the processors are working at the same time, allowing us to reduce the time this task takes by a factor of 4. This vast increase in performance is the reason that almost all modern computing has come to rely on parallelism in some form.

## Types of Parallelism

We can classify the type of parallelism a job is utilizing based on how it is divided among processing components:
- *Task parallel* jobs are those that have each processing component running a different task from one another, which may all operate on the same or different sets of input data.
- *Data parallel* jobs essentially run the same process or algorithm on different segments of the input data set at the same time in order to complete the process faster. This type of parallelism describes the pseudocode example above and is the primary type of parallelism considered throughout this series.
  
Many parallel computing jobs are a combination of both task and data parallelism. Consider two groups of four processors running two different kinds of tasks: the job as a whole is task parallel because two tasks are being performed, but it is also data parallel because the data for each task is divided into fourths to make completion of each task faster.

In addition to the way that the job is divided, we can also classify a job's parallelism based on the way processing units running the job store relevant values and communicate among themselves:
- *Shared address space* parallelism means that the units that are completing the job all have access to a centralized data store and can communicate simply by saving and retrieving values from the centralized location.  
This is commonly the case in multicore computers and GPUs due to the reduced amount of time spent communicating between devices enabled by the shared memory, and is the primary type of address space parallelism this series is concerned with.
- *Distributed address space* parallelism means that the processing units working on the job are entirely data-independent of one another. If two processors need to communicate or share data, they do so by explicitly passing data to one another, a process known as *message passing*.  
This is primarily used in multicomputer parallelism because the computers used are entirely separate from one another, but is more costly performance-wise than shared memory, so it is usually avoided when performance is important, as it is in most parallel applications.

# Introduction to the GPU

Compared to the CPUs, which have been powering computers in their earliest forms, GPUs or **G**raphics **P**rocessing **U**nits are a modern innovation, having only been around since the late 1990s. In their initial stages of development, GPUs were intended to be secondary devices that the CPU could offload the increasingly complex task of rendering (representing 3D meshes in one or more 2D images) onto. Because of this, GPUs had to be designed to perform many calculations simultaneously in order to keep up with the display rate of the monitor, making them highly parallel for that very specialized task, but very difficult to take advantage of for purposes outside of rendering textures and meshes.  
Later on, languages like CUDA and OpenCL were developed and the design of GPUs were slightly modified in order to allow GPUs to perform a more diverse set of tasks that are still highly parallel. These General Purpose GPUs (GPGPUs) are now the market standard when it comes to GPUs.  

## How GPUs Work

In essence, GPUs consist of dozens, sometimes hundreds of individual execution units that can complete instructions in parallel with one another. Each unit is responsible for a single execution _thread_, which represents a single sequential process that can be run in parallel. To carry out a parallel tasks, threads are grouped together into thread _blocks_ which all connect to the same shared memory pool and run the same process, called a _kernel_. Kernels are launched by the CPU, which then initializes a given set of threads to run as a block until the task is completed, at which point they are released from the block and are available for other tasks. Multiple kernels can also run parallel to one another on the same GPU provided there are enough threads available, allowing both data and task parallelism at the same time.

[Next: GPU Architecture](https://github.com/rshipley160/learn-cuda/wiki/GPU-Architecture)