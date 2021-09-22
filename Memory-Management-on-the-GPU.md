## GPU Memory Types in CUDA

Just as the GPU has three separate types of physical memory, (registers, cache, and shared memory) CUDA provides three different types of memory for GPU variables:  

- *Local* variables or *thread-local* variables are those that are stored on the registers dedicated to each thread and can only be accessed by the thread that "owns" those registers. Because they are stored in the register banks, thread-local variables have the fastest memory access time\*. Within a kernel, thread-local variables are declared like any other variable, with just a datatype and and variable name.  
(Ex: `float local_value;`)  

- *Shared* variables are variables that can be shared by an entire block, and are stored in the shared SM group cache. Access times for this type of variable are still very fast, but not quite as fast as local variable accesses.  
(Ex: `__shared__ float shared_value;`)  
  
- *Global* variables are stored in device-wide shared memory and are the slowest to access by far, requiring hundreds of compute cycles' worth of time to complete.  
(Ex: `__device__ float global_value;`)  
 
   - *Constant* variables are a form of global variable that are read-only. Because they are immutable, the values of constant variables are cached by each SM prior to kernel execution, making them much faster to access than true global variables.  
(Ex: `__constant__ float constant_value;`)

\* Caution should be taken when using local memory to store arrays or other large data types, as these values are usually to large to be stored in register memory and usually end up being stored in cache memory instead, which can affect access times.