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

Natural design for this idea would be to have your Schrodinger's 
equation as a python function. This is available in QuTiP's
`mesolve`. QuTiP also allows the user to provide the list of 
time steps via the list `times`. The challenge now is to be able
to differentiate this equation in time and calculate the derivative
at say all the times that were passed in the `times` list.

To do this, we would need to pass the Schrodinger equation representation
into a framework that allows autodiff, such as JAX. There is a  nice
[GSoC 2019 project](https://dpananos.github.io/posts/2019/05/blog-post-14/)
blog post by a student explaining how this could be done for a general ODE


## [Enhancement] JAX-2-tex

During the autodiff of quantum routines,
it might be very instructive to see what autodiff
does under the hood and get the mathematical 
expressions that autodiff is utilizing along
the way. 
[JAX-2-tex](https://github.com/google-research/google-research/tree/master/jax2tex)
can allow users to 
look at the gradient expression that
JAX uses. 


We can probably add a keyword argument to grad calls in `qgrad`
for `jax2tex` in qgrad that allows the user to look at the
analytical expressions, they are trying to autodifferentiate. 
This should also be very useful for debugging. 
