As we alluded to in the previous tutorial, this tutorial will cover events and how they can be used to order execution of asynchronous streams to ensure that no data hazards are introduced.

## Setup

To help us understand events and other concepts moving forward, we are going to work through a brand new problem: the quadratic formula. Specifically we are going to be implementing a vectorized version of the quadratic formula that can calculate the solution to several hundreds of quadratic equations at once. Our algorithm will also utilize multiple streams in order to perform applicable parts of the algorithm in parallel.

<img src="https://github.com/rshipley160/learn-cuda-images/blob/main/Events%20and%20Dependencies/QuadraticGraph.png" align="right" width="250"/>

### How do we parallelize the quadratic formula?

The first way we can parallelize the quadratic formula is by operating on many sets of operands at once, or _vectorizing_ the operation as is common practice when parallelizing operations on a GPU. To do this, we simply store our operands in an array rather than keeping track of individual elements, and then each thread's id is used to determine which operands it uses during its operation.

Next let's determine what parts of the quadratic formula can be performed in parallel with one another. To do this, we can create a _computational graph_ that represents the quadratic formula. Computational graphs are simple diagrams that show the flow of a complex computation as a series of smaller, interconnected operations, with operations represented as nodes and the inputs and outputs of the operations represented as data. If you look at the formula and diagram to the right, you should fairly quickly be able to begin "reading" the graph and seeing that it does indeed represent the quadratic formula.

The graph is important because it allows us to see dependencies between operations and opportunities for concurrent execution very quickly. Dependencies are visible through the vertical links in the graph; operations in the lower part of the graph are dependent on operations that they are linked to higher up in the graph. Similarly, operations that sit at the same vertical level of the graph can be performed concurrently as soon as the operation they are dependent on is met. This allows for our initial two operations, calculating b squared and -4ac, to be done at the same time.