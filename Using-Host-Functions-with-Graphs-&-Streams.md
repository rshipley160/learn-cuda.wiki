There may be times when we want to call a function that runs on the host from a graph, which is precisely what this type of node is for.  
To create a host node in a graph, we must first define the host function that will be called. For our purposes, we are going to create a simple host function that prints out an integer when it is called.
```cuda
void CUDART_CB printValue(void *userData) {
    int value = *((int *)userData);

    printf("%d\n",value);
}
```
This function looks slightly different than it might if we were going to be using it outside of a CUDA context.  
The first thing to notice is the addition of CUDART_CB to the function declaration. This just tells the compiler that this function is compatible with CUDA runtime callbacks, which is what the host graph node uses.
The other thing to notice is that the function takes a void pointer as a parameter instead of an integer like you might expect.  
This is a restriction imposed by the fact that this function is a callback. Using a void pointer to pass parameters allows for any and all data types to be passed to a callback function while only having to account for a single function type on the side of the CUDA developers.
So, because we know that the actual parameter being passed is an integer, we "extract" the data out of the void pointer parameter at the top of the function and then continue on as normal. 

If we have more than one parameter, we can make the process of extracting our data easier on ourselves by creating a custom struct, and then casting the void pointer to that struct type before using the values the struct contains
```cuda
struct myStruct {
    float myFloat;
    int myInt;
};
 
void CUDART_CB printValues (void *userData) {
    myStruct values = *((myStruct *)userData);

    printf("%d\n",values.myInt);
    printf("%f\n",values.myFloat);
}
```

To actually create the host node in the graph, we create a params object that holds the function and the data, and then add that information to the graph as a host node
```cuda
    cudaGraphNode_t hostNode;
    cudaHostNodeParams hostParams = {0};
    hostParams.fn = printValues;

    myStruct values = {0};
    values.myInt = 9;
    values.myFloat = 4.54;

    hostParams.userData = (void *)&values;
    cudaGraphAddHostNode(&hostNode, quadraticGraph, NULL, 0, &hostParams);
```