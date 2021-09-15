The GPU, or **G**raphics **P**rocessing **U**nit was initially intended to be a secondary device that the CPU could offload the increasingly complex task of rendering (representing 3D meshes in one or more 2D images) onto. Because of this, GPUs had to be designed to perform many calculations very quickly in order to keep up with the stream of images needing to be displayed. This was accomplished by making the GPU highly parallel, allowing for multiple parts of an image to be rendered at once and thus reducing the total amount of time it took to render an image compared to the CPU.  

To get an idea of the vast difference in computing that GPUs brought, check out this [awesome visual demonstration by _Mythbusters_ duo Adam Savage and Jamie Hyneman.](https://www.youtube.com/watch?v=-P28LKWTzrI)

Early on, GPUs were highly specialized for rendering, meaning it was difficult if not impossible to harness their capabilities for other compute tasks, but eventually GPU architectures were modified slightly and GPU programming languages were developed to enable GPUs to be used for a more generic workload, allowing them to be used for complex, time-consuming tasks such as machine learning and physics simulations, among many more.

## How CPUs Work

Before getting to how GPUs work, it is handy to know how a CPU works for comparison, because both use the same types of internal components and largely follow the same processing pattern. At a high level, a typical CPU consists of 3 main components, shown below, which are: the _control unit_, a microprocessor within the CPU that determines what the other components in the CPU should do based on the instructions it receives; the _Arithmetic Logic Unit_ (ALU) which is responsible for carrying out the operations done by the CPU, and _cache memory_ which stores data directly on the chip for high-speed access after it has initially been loaded from slower, but much larger _Random Access Memory_ (RAM), also called main memory.
<p align="center">
<img height="350px" src="https://picc.io/DcuN-v8.png" alt = "A depiction of a basic CPU, including a control unit that shares a data path with the ALU and the cache"/>
</p>
The typical CPU processing cycle begins when the CPU receives an instruction. The instruction is decoded by the control unit, which then retrieves the necessary data, first looking for it in the cache and then loading it from RAM if the needed data is not in the cache. The control unit then sends the data to the ALU and signals it to perform the necessary operations, and finally routes the resulting data back to the cache and/or a destination outside the CPU. This process, repeated hundreds of thousands of times per second, is what makes up modern day computing.

## How GPUs Work

GPUs work somewhat similarly to CPUs, just on a much larger scale. Rather than one ALU, GPUs have dozens of execution units that are functionally similar to the ALU. GPUs also have an analog for the CPU control unit, known as the _streaming multiprocessor_. The streaming multiprocessor 