[Previous: Intro to Asynchronous Computing](https://github.com/rshipley160/learn-cuda/wiki/Intro-to-Asynchronous-Computing)

In the last article, we went over the basic concept of asynchronous computing, most importantly that it frees up the CPU to perform other tasks while our GPU kernel is running.  

Now let's put our knowledge of asynchronous execution to work by making two functions that checks to see if the sum of two arrays is equivalent. In each function, we will have the CPU compute the sum of one array and the GPU will compute the sum of the other, using the one-block reduction kernel introduced in [the Reduction tutorial.](https://github.com/rshipley160/learn-cuda/wiki/Reduction). One of the functions will do this in a synchronous manner, while the other will do it asynchronously.

## Synchronous Sum Comparison

First let's go ahead and define the synchronous version of our sum-comparison function so that we have something to base the asynchronous version off of.
For this function, we will need to accept both CPU and GPU array pointers, as well as their respective sizes, and we are going to output an integer - 0 if the sums are equal, a positive number if the CPU array is greater than the GPU array, and a negative number if the GPU array is greater - which is just the difference of the CPU and GPU sums. Knowing this allows us to write our function header:

```cuda
int sum_comp_sync(int *h_arr, int h_arrSize, int *d_arr, int d_arrSize) {
```

Now we need to know what this function is actually going to do. Based on the article summary at the top, we can come up with three basic steps:
1. Sum device array values on the GPU  
2. Sum host array values on the CPU
3. Copy GPU sum to host value
4. Subtract GPU sum from CPU sum and return difference

To sum the device array values, all we have to do is run the one-block reduction kernel you should already have on hand. If you don't, here it is again:
```cuda
// Sum the contents of an array to a single value
__global__ void block_add_reduce(int *array, int arraySize) {
    int id = threadIdx.x;

    for (int stride = blockDim.x; stride>0; stride >>= 1) {
        if (id < stride)
            array[id] += array[id + stride];

        __syncthreads();
    }
}
```

With that inserted into your code somewhere above the `sum_comp_sync` function, we can now configure and launch the reduction kernel in the first line after the function header:

```cuda
    block_add_reduce<<<1, d_arrSize / 2>>>(d_arr, d_arrSize);
```

Keep in mind that we are using a relatively fragile version of a GPU reduction; the input can be no larger than 2048 elements and must contain an even number of elements. With that caveat out of the way though, we can implement the CPU array sum using a simple for loop:

```cuda
    int cpu_sum = 0;
    for (int i=0; i<h_arrSize; i++)
        cpu_sum += h_arr[i];
```

Next we have to copy the GPU's sum, located in d_array[0], over to the host side so that we can subtract it from the CPU's value, which we can accomplish using a call to cudaMemcpy.
```cuda
    int gpu_sum;
    cudaMemcpy(&gpu_sum, d_array, sizeof(int), cudaMemcpyDeviceToHost);
```
By passing the pointer to the host integer value and specifying that we only want to copy a single integer, we are allowing the GPU to copy d_array[0] directly onto `gpu_sum`.  
Finally, we can take the difference of the two values and return the result:
```cuda
    return cpu_sum - gpu_sum;
```

Here's a look at the completed sum_comp_sync function:
```cuda
int sum_comp_sync(int *h_arr, int h_arrSize, int *d_arr, int d_arrSize) {
    block_add_reduce<<<1, d_arrSize / 2>>>(d_arr, d_arrSize);

    int cpu_sum = 0;
    for (int i=0; i<h_arrSize; i++)
        cpu_sum += h_arr[i];

    int gpu_sum;
    cudaMemcpy(&gpu_sum, d_array, sizeof(int), cudaMemcpyDeviceToHost);

    return cpu_sum - gpu_sum;
}
```

## Asynchronous Sum Comparison

This tutorial series is a work in progress with regular updates. This section hasn't been completed yet but will be soon.