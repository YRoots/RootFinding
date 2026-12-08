import numpy as np
from numba import njit
import itertools
import functools
import warnings
import yroots.ChebyshevSubdivisionSolver as ChebyshevSubdivisionSolver
import yroots.ChebyshevApproximator as ChebyshevApproximator
from yroots.polynomial import MultiCheb,MultiPower

def _printRootCount(numRoots):
    """Prints how many roots are being returned, closing out the solver's progress marks."""
    finish_string = '\n' + f"Found {numRoots} roots"
    print((finish_string if numRoots != 1 else finish_string[:-1]),end='\n\n')

def _normalizedCoefficients(poly):
    """Returns poly's coefficients divided by the power of two that puts the largest in [0.5, 1).

    Dividing by a power of two is exact, so the polynomial keeps its roots and every coefficient
    keeps its digits. It brings coefficients of any size to order 1, where a bound of macheps
    times their size can neither swamp them nor underflow to 0.

    Parameters
    ----------
    poly : MultiPower or MultiCheb
        The polynomial to normalize.

    Returns
    -------
    coeff : numpy array
        The normalized coefficients, as floats. The zero polynomial is returned unchanged.
    """
    coeff = np.asarray(poly.coeff, dtype=float)
    largest = np.max(np.abs(coeff))
    if largest == 0 or not np.isfinite(largest):
        return coeff
    #ldexp scales by 2**-e directly, which stays exact for subnormal coefficients, where forming
    #2.**-e first would overflow.
    return np.ldexp(coeff, -np.frexp(largest)[1])

def _basisGrowth(shape, a, b, chebyshev):
    """How large each basis term of a coefficient tensor of the given shape gets on the box [a,b].

    On [-1,1] every Chebyshev polynomial and every power of x is at most 1 in absolute value.
    Outside it they grow: for |x| <= R with R >= 1, |T_k(x)| <= T_k(R) = cosh(k arccosh R) and
    |x^k| <= R^k. R is taken per dimension as max(1, |a_i|, |b_i|).

    Parameters
    ----------
    shape : tuple of int
        The shape of the coefficient tensor.
    a, b : numpy array
        The lower and upper bounds of the box in each dimension.
    chebyshev : bool
        True for the Chebyshev basis, False for the power basis.

    Returns
    -------
    growth : numpy array
        The bound for each term, with the given shape. It is 1 everywhere when the box lies in [-1,1]^n.
    """
    R = np.maximum(1., np.maximum(np.abs(a), np.abs(b)))
    factors = []
    for n, r in zip(shape, R):
        k = np.arange(n)
        with np.errstate(over='ignore'):
            factors.append(np.cosh(k*np.arccosh(r)) if chebyshev else r**k)
    return functools.reduce(np.multiply.outer, factors)

def polynomialInputError(coeff, a, b, power, macheps=2**-52):
    """Bounds the error of a polynomial given as coefficients, anywhere on the box [a,b].

    The polynomial is exact, so its error is rounding: in the coefficients themselves and, for the
    power basis, in their conversion to the Chebyshev basis. Both are measured from the
    coefficients the user gave, since the conversion's own result can be far smaller than its
    rounding: in Chebyshev form T_20 is one coefficient of 1, in power form its coefficients sum
    to 2.3e7.

    - Chebyshev coefficient c_k is off by at most macheps*|c_k|, which on the box moves the
      polynomial by at most macheps*|c_k|*|T_k(R)|.
    - Converting the power term c_k x^k rounds about |k| times (|k| the total degree), each time by
      macheps relative to positive partial sums of the term. Those sums, weighted by T_j(R), add up
      to R^k, so the term contributes at most about macheps*(1 + |k|)*|c_k|*R^k on the box.

    The identically zero polynomial gets macheps. A relative error of exactly 0 made solve report
    no roots for a polynomial that vanishes everywhere.

    Parameters
    ----------
    coeff : numpy array
        The coefficients, ideally normalized by _normalizedCoefficients.
    a, b : numpy array
        The lower and upper bounds of the search box in each dimension.
    power : bool
        True for power-basis (MultiPower) coefficients, False for Chebyshev (MultiCheb) ones.
    macheps : float
        Machine epsilon.

    Returns
    -------
    error : float
        The bound. It is inf when the growth on the box overflows.
    """
    absCoeff = np.abs(coeff)
    if not absCoeff.any():
        return macheps
    growth = _basisGrowth(coeff.shape, a, b, chebyshev=not power)
    if power:
        totalDegree = functools.reduce(np.add.outer, [np.arange(n) for n in coeff.shape])
        weights = 1 + totalDegree
    else:
        weights = 1
    with np.errstate(over='ignore', invalid='ignore'):
        error = macheps*np.sum(weights*absCoeff*growth)
    return error if error > 0 else macheps

def _warnDuplicateRoots(dupSets, stacklevel=1):
    """Warns once about every set of roots that could not be told apart from each other.

    Parameters
    ----------
    dupSets : list of numpy array
        One (k, dim) array per bounding box that reports k > 1 roots, in the original coordinates.
    stacklevel : int
        Passed on to warnings.warn, counting from the caller of this function, so the warning
        can point at the user's call to solve.
    """
    if len(dupSets) == 0:
        return
    def formatRoot(root):
        return "(" + ", ".join(f"{x:.16g}" for x in root) + ")"
    lines = [f"  Set {i+1}: " + ", ".join(formatRoot(root) for root in roots)
             for i, roots in enumerate(dupSets)]
    warnings.warn("The roots in each of the following sets might be duplicates of each other:\n"
                  + "\n".join(lines)
                  + "\nWe suggest you check the rank of the Jacobian at these points.",
                  stacklevel=stacklevel+1)

def _warnUnresolvedBoxes(boxes, minBoundingIntervalSize, stacklevel=1):
    """Warns once about every box the solver returned without narrowing it to minBoundingIntervalSize.

    The solver stops on a box when the error of the approximations is as large as the functions
    themselves there, so it cannot tell where in the box the roots are. The roots it reports in
    such a box are estimates: there may be more of them, merged into one, or the reported one
    may be off by up to the box's width.

    Parameters
    ----------
    boxes : list of numpy array
        Each a (dim, 2) box in the original coordinates.
    minBoundingIntervalSize : float
        The size solve tried to narrow every box to.
    stacklevel : int
        Passed on to warnings.warn, counting from the caller of this function.
    """
    if len(boxes) == 0:
        return
    def formatBox(box):
        return " x ".join(f"[{lo:.6g}, {hi:.6g}]" for lo, hi in box)
    lines = [f"  Box {i+1}: " + formatBox(box) for i, box in enumerate(boxes)]
    warnings.warn("Could not narrow the roots in the following boxes down to minBoundingIntervalSize "
                  f"({minBoundingIntervalSize:g}):\n" + "\n".join(lines)
                  + "\nThe error of the functions is as large as the functions themselves there, so roots "
                  "in these boxes may be missing, merged or inaccurate. For polynomial input, a smaller "
                  "search interval or a better conditioned form of the polynomial can help.",
                  stacklevel=stacklevel+1)

def solve(funcs,a=-1,b=1, verbose = False, returnBoundingBoxes = False, exact=False, minBoundingIntervalSize=1e-5, max_cpu=1,
          parallel_depth=1):
    """Finds and returns the roots of a system of functions on the search interval [a,b].

    Generates an approximation for each function using Chebyshev polynomials on the interval given,
    then uses properties of the approximations to shrink the search interval. When the information
    contained in the approximation is insufficient to shrink the interval further, the interval is
    subdivided into subregions, and the searching function is recursively called until it zeros in
    on each root. A specific point (and, optionally, a bounding box) is returned for each root found.

    NOTE: YRoots uses just-in-time compiling with an on-disk cache. The first time the solver is called at
    a given dimension on any given install, numba compiles the required specializations (which takes several
    seconds or minutes) and writes them to ``yroots/__pycache__/`` as ``.nbi``/``.nbc`` files. Every later Python
    process that solves a system of that same dimension loads the compiled code from disk on first call
    instead of recompiling. The cache is invalidated automatically when the source file or the numba
    version changes, and it is rebuilt lazily on the next call. Because the cache is keyed by the dimension
    of the system (a new type signature per dimension), the very first solve at each new dimension on a
    fresh install still pays a one-time compile cost.

    After the cache is keyed for a certain dimension, a fresh Python process still pays roughly one second or less of
    import overhead the first time it does ``import yroots`` (for numpy, numba, and the yroots modules
    themselves), and each new dimension adds roughly 30-50 ms to its first solve call for reading the
    cached binaries from disk, linking them, and populating numba's dispatch table. However, both costs are
    per-process rather than per-call, essentially replacing a multi-second/minute warmup with a couple seconds of warmup.

    NOTE: The solve function is only guaranteed to work well on systems of equations where each function
    is continuous and smooth and each root in the interval is a simple root. If a function is not
    continuous and smooth on an interval or an infinite number of roots exist in the interval, the
    solver may get stuck in recursion or the kernel may crash. Nearly singular systems (e.g. equations that
    are almost multiples of each other, so the Jacobian at a root is close to singular) can also hit
    Python's recursion limit and raise a RecursionError instead of returning the root; raising
    minBoundingIntervalSize does not prevent this, and lowering it can make the solver hang (see below).

    Examples
    --------

    >>> f = lambda x,y,z: 2*x**2 / (x**4-4) - 2*y**2 + .5*z
    >>> g = lambda x,y,z: 2*x**2*y / (y**2+4) - 2*y + 2*x*z
    >>> h = lambda x,y,z: 2*z / (z**2-4) - 2*z
    >>> roots = yroots.solve([f, g, h], np.array([-0.5,0,-2**-2.44]), np.array([0.5,np.exp(1.1376),.8]))
    >>> print(roots)
    [[-4.46764373e-01  4.44089210e-16 -5.55111512e-17]
     [ 4.46764373e-01  4.44089210e-16 -5.55111512e-17]]
    


    >>> M1 = yroots.MultiPower(np.array([[0,3,0,2],[1.5,0,7,0],[0,0,4,-2],[0,0,0,1]]))
    >>> M2 = yroots.MultiCheb(np.array([[0.02,0.31],[-0.43,0.19],[0.06,0]]))
    >>> roots = yroots.solve([M1,M2],-5,5)
    >>> print(roots)
    [[-0.98956615 -4.12372817]
     [-0.06810064  0.03420242]]

    Parameters
    ----------
    funcs : list
        List of functions for searching. NOTE: Valid input is restricted to callable Python functions
        (including user-created functions) and yroots Polynomial (MultiCheb and MultiPower) objects.
        String representations of functions are not valid input.
    a : list or numpy array
        An array containing the lower bound of the search interval in each dimension, listed in
        dimension order. If the lower bound is to be the same in each dimension, a single float input
        is also accepted. Defaults to -1 in each dimension if no input is given.
    b : list or numpy array
        An array containing the upper bound of the search interval in each dimension, listed in
        dimension order. If the upper bound is to be the same in each dimension, a single float input
        is also accepted. Defaults to 1 in each dimension if no input is given.
    verbose : bool
        Defaults to False. When True, prints progress of approximation and rootfinding to the terminal.
        Useful for long-running systems.
    returnBoundingBoxes : bool
        Defaults to False. Whether or not to return a precise bounding box for each root.
    exact : bool
        Defaults to False. Whether transformations performed on the approximation should be performed
        with higher precision to minimize error.
    minBoundingIntervalSize : float
        Defaults to 1e-5. If a root is found with a bounding interval of size > minBoundingIntervalSize in
        each dimension, the functions are solved again on the smaller interval. Setting too small could cause
        issues if the functions can't be evaluated accurately on points close together, and will increase solve
        times. Should give more accurate roots when smaller. This number is absolute when the bounding interval in
        question is in [-1,1], and relative otherwise. So if an interval has an endpoint of magnitude > 1, then
        minBoundingIntervalSize is multiplied by that value for that dimension.

        Warning: if this is too large, the bounding boxes may be too wide to separate nearby roots,
        so some roots may be missed or reported together. If it is too small, the solver may take a
        very long time or hang. This happens when the error in a root's location becomes bigger than
        minBoundingIntervalSize, so the solver can never shrink the box enough to stop. Ill-conditioned
        systems have larger errors, so they tend to hang at wider values of minBoundingIntervalSize.
        Keep it well above the accuracy the roots can actually be found to.
    max_cpu : int
        Defaults to 1. Max number of allowed cpus when solving subdivided regions.
    parallel_depth : int
        Defaults to 1. Subdivision depth at which child tasks start being pushed to the worker
        pool. Higher values keep work serial for longer before parallelizing.

    Returns
    -------
    roots : numpy array
        The roots of the system of functions on the interval.
    boundingBoxes : numpy array, optional
        Only returned when ``returnBoundingBoxes`` is True. The exact intervals (boxes) in
        which each root is bound to lie.

    Warns
    -----
    UserWarning
        Once per call, listing the sets of roots that might be duplicates of each other, and once
        listing the boxes the solver could not narrow down to minBoundingIntervalSize because the
        error of the functions is as large as the functions there. Roots in those boxes may be
        missing, merged or inaccurate. For polynomial input that error includes the rounding of its
        coefficients on the search interval, which outside [-1,1] grows with the degree.
    """
    dupSets, unresolvedBoxes = [], []
    result = _solve(funcs, a, b, verbose, returnBoundingBoxes, exact, minBoundingIntervalSize, max_cpu,
                    parallel_depth, dupSets, unresolvedBoxes)
    #Warn once for the whole solve, pointing at the caller of solve.
    _warnDuplicateRoots(dupSets, stacklevel=2)
    _warnUnresolvedBoxes(unresolvedBoxes, minBoundingIntervalSize, stacklevel=2)
    return result

def _solve(funcs, a, b, verbose, returnBoundingBoxes, exact, minBoundingIntervalSize, max_cpu, parallel_depth,
           dupSets, unresolvedBoxes):
    """The body of solve, which calls itself to re-solve on smaller intervals.

    Takes the same arguments as solve, plus two lists that every call adds to, so that solve can
    warn about all of them once: dupSets, the sets of possibly duplicate roots, and
    unresolvedBoxes, the boxes that could not be narrowed to minBoundingIntervalSize.
    """
    # Ensure input functions and upper/lower bounds are valid
    if type(funcs) != list and type(funcs) != np.ndarray:
        funcs = [funcs]
    for i in range(len(funcs)):
        if not hasattr(funcs[i], '__call__'):
            raise ValueError(f"Invalid input: input function {i} is not callable")
    dim = len(funcs)
    if type(a) == list:
        a = np.array(a)
    if type(b) == list:
        b = np.array(b)
    if type(a) != np.ndarray:
        a = np.full(dim,a)
    if type(b) != np.ndarray:
        b = np.full(dim,b)
    if len(a) != len(b):
        raise ValueError(f"Invalid input: {len(a)} lower bounds were given but {len(b)} upper bounds were given")
    if (b<a).any():
        raise ValueError(f"Invalid input: at least one lower bound is greater than the corresponding upper bound.")
    polys = np.array(funcs)
    errs = np.array([0.]*dim)
    unit_box = True
    # Check if original region is in the unit box
    if not np.allclose(a,-np.ones_like(a)) or not np.allclose(b,np.ones_like(b)):
        unit_box = False
    # Get an approximation for each function.
    if verbose:
        print("Approximation shapes:", end=" ")

    if not unit_box:
        alphas = (b - a) / 2
        betas = (b + a) / 2

    for i in range(dim):
        if isinstance(funcs[i], (MultiPower, MultiCheb)):
            isPower = isinstance(funcs[i], MultiPower)
            coeff = _normalizedCoefficients(funcs[i])
            polys[i] = MultiPower(coeff, clean_zeros=False).to_cheb() if isPower else coeff
            errs[i] = polynomialInputError(coeff, a, b, isPower)
            if not unit_box:
                #errs[i] already grows with the box. The rounding transformCheb adds for the transform
                #itself does not yet, so on boxes wider than [-1,1] it is understated: see the TODO in
                #ChebyshevSubdivisionSolver.getTransformationError.
                polys[i], errs[i] = ChebyshevSubdivisionSolver.transformCheb(polys[i], alphas, betas, errs[i], exact)
        else:
            polys[i], errs[i] = ChebyshevApproximator.chebApproximate(funcs[i],a,b)
        if verbose:
            print(f"{i}: {polys[i].shape}", end = " " if i != dim-1 else '\n')
    if verbose:
        print(f"Searching on interval {[[a[i],b[i]] for i in range(dim)]}")

    #Solve the Chebyshev polynomial system
    boundingBoxes = ChebyshevSubdivisionSolver.solveChebyshevSubdivision(polys,errs,verbose,exact, constant_check=True,
                low_dim_quadratic_check=True, all_dim_quadratic_check=False, max_cpu=max_cpu, parallel_depth=parallel_depth,
                warnDuplicates=False)
    
    #If the bounding box is the entire interval, subdivide it!
    usingSubdivision = np.all(b-a > minBoundingIntervalSize)
    if len(boundingBoxes) == 1 and np.all(boundingBoxes[0].finalDimSize() == 2) and usingSubdivision:
        #Subdivide the interval and resolve to get better resolution across different parts of the interval
        yroots, boundingBoxes = [], []
        for val in itertools.product([False, True], repeat=len(a)):
            #Split almost in half
            #TODO: Do we need to combine bounding boxes in this step of the recursion as well?
            #      For now it seems safe enough to assume we won't have any roots on the midpoints.
            midPoint = a + (b - a) * 0.51234912839471234
            newA = np.where(val, midPoint, a)
            newB = np.where(val, b, midPoint)
            #Solve recursively
            if verbose:
                print("Re-solving on:", newA, newB)
            roots, boxes = _solve(funcs, newA, newB, verbose, True, exact, minBoundingIntervalSize, max_cpu,
                                  parallel_depth, dupSets, unresolvedBoxes)
            if len(roots) != 0:
                boundingBoxes.append(boxes)
                yroots.append(roots)
        if len(yroots) > 0:
            yroots = np.vstack(yroots)
            boundingBoxes = np.vstack(boundingBoxes)
        else:
            #Always hand back arrays of the documented shape, even when nothing was found
            yroots = np.empty((0,dim))
            boundingBoxes = np.empty((0,dim,2))
        if verbose:
            _printRootCount(len(yroots))
        if returnBoundingBoxes:
            return yroots, boundingBoxes
        else:
            return yroots
    
    #TODO: Handle if we have extra roots at the top level.

    #If any of the bounding boxes is too large, re-solve that box.
    #Each entry is (roots, boxes, isDupSet), where isDupSet says whether its roots might be duplicates.
    entries = []
    #Get the relative max size in each dimension. If a or b > 1 in magnitude, minBoundingIntervalSize is a relative number.
    #If they are < 1 in magnitude, it is an absolute number.
    scale = functools.reduce(np.maximum, [np.abs(a),np.abs(b), 1])
    relMaxSize = minBoundingIntervalSize * scale
    for box in boundingBoxes:
        newA, newB = ChebyshevApproximator.transform(box.finalInterval.T,a,b)
        if np.all(newB - newA > relMaxSize):
            #Re-solve this box
            if verbose:
                print("Re-solving on:", newA, newB)
            roots, boxes = _solve(funcs, newA, newB, verbose, True, exact, minBoundingIntervalSize, max_cpu,
                                  parallel_depth, dupSets, unresolvedBoxes)
            if len(roots) > 0:
                entries.append((roots, boxes, False))
        else:
            #Transform back
            transformedBox = ChebyshevApproximator.transform(box.finalInterval.T,a,b).T
            #Get the roots from this box, and repeat the box once per root it reports, so
            #finalRoots and finalBoxes stay index-aligned. A box that could not separate the
            #roots inside it reports more than one, and each of them gets that same box.
            boxRoots = ChebyshevSubdivisionSolver.getRootsInInterval(box)
            #Not re-solved, yet wider than minBoundingIntervalSize in some dimension: the solver
            #stopped here because it could not tell where in the box the roots are. A box with
            #several roots is already reported as a set of possible duplicates.
            if len(boxRoots) == 1 and np.any(newB - newA > relMaxSize):
                unresolvedBoxes.append(transformedBox)
            entries.append((ChebyshevApproximator.transform(np.array(boxRoots),a,b),
                            np.repeat(transformedBox[np.newaxis], len(boxRoots), axis=0), len(boxRoots) > 1))

    #A box that could not separate its roots reports more than one.
    dupSets.extend(entry[0] for entry in entries if entry[2])
    finalRoots = [entry[0] for entry in entries]
    finalBoxes = [entry[1] for entry in entries]
    if len(finalBoxes) != 0:
        finalBoxes = np.vstack(finalBoxes)
    else:
        finalBoxes = np.empty((0,dim,2))
    if len(finalRoots) != 0:
        finalRoots = np.vstack(finalRoots)
    else:
        finalRoots = np.empty((0,dim))
    
    # Find and return the roots (and, optionally, the bounding boxes)
    if verbose:
        _printRootCount(len(finalRoots))
    if returnBoundingBoxes:
        return finalRoots, finalBoxes
    else:
        return finalRoots
