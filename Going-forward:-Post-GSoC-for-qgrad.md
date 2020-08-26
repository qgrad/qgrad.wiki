# Full Interface with QuTiP 

As GSoC 2020 concludes, we wrap up qgrad that is now able to support
auto differentiation of of a subset of common quantum routines
available in QuTiP. Looking ahead, the aim is to **fully** interface
QuTiP with qgrad.

## JAX <> QuTiP
At the moment, qgrad uses JAX as its backend and there are
some interfacing issues that need to be overcome if JAX is to
be used. These interfacing issues are fully detailed in this
[blog post](https://araza6.github.io/posts/qobj-jax-interface/)

Apart from JAX, there are two other major autodiff libraries: 
Pytorch and TensorFlow. Pytorch has limited support for complex 
numbers (at least for now), so it might not be the best candidate.
TensorFlow, on the other hand, has full support for complex
tensors. 

## TensorFlow <> QuTiP
A natural to make TensorFlow interface with QuTiP's Qobj is to
have a hook that converts a Qobj into a TensorFlow tensor every time a call
to auto differentiate a Qobj is made. 
[TensorFlow Quantum](https://www.tensorflow.org/quantum) 
(See also https://www.tensorflow.org/quantum/tutorials/gradients)
implements something similar using `tfq.convert`. 

# Other Possible Directions

On top of basic auto differentiability, one can start
building up higher-level tools for specific tasks
and branch off from there. Two other possible 
directions are as follows 

## (Auto)Differentiating the evolution of a Schrodinger's Equation

Autodiff of the evolution of Schrodinger equation would involve
differentiating through a sequence of Ordinary 


## [Enhancement] JAX-2-tex

During the autodiff of quantum routines,
it might be very instructive to see what autodiff
does under the hood and get the mathematical 
expressions that autodiff is utilizing along
the way. JAX-2-tex can allow users to 
look at the gradient expression that
JAX uses. 
https://twitter.com/sschoenholz/status/1297933277735469057

Also see Pennylane’s 
KerasLayer(qnode, weight_shapes, output_dim)
Converts a QNode() to a Keras Layer.

Here: https://pennylane.readthedocs.io/en/stable/code/qml_qnn.html
