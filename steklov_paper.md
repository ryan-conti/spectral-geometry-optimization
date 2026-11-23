<!-- Source: provided 29-page PDF, arXiv:2007.15033v1 (2020). Display equations transcribed in LaTeX; figures extracted from the PDF. -->

# Computation of free boundary minimal surfaces via extremal Steklov eigenvalue problems

**Chiu-Yen Kao, Braxton Osting, and Édouard Oudet**

## Abstract

Recently Fraser and Schoen showed that the solution of a certain extremal Steklov eigenvalue problem on a compact surface with boundary can be used to generate a free boundary minimal surface, i.e., a surface contained in the ball that has (i) zero mean curvature and (ii) meets the boundary of the ball orthogonally (doi:10.1007/s00222-015-0604-x). In this paper, we develop numerical methods that use this connection to realize free boundary minimal surfaces. Namely, on a compact surface, $\Sigma$, with genus $\gamma$ and b boundary components, we maximize $\sigma_j(\Sigma,g)L(\partial\Sigma,g)$ over a class of smooth metrics, g, where $\sigma_j(\Sigma,g)$ is the j-th nonzero Steklov eigenvalue and $L(\partial\Sigma,g)$ is the length of $\partial\Sigma$. Our numerical method involves (i) using conformal uniformization of multiply connected domains to avoid explicit parameterization for the class of metrics, (ii) accurately solving a boundary-weighted Steklov eigenvalue problem in multi-connected domains, and (iii) developing gradient-based optimization methods for this non-smooth eigenvalue optimization problem. For genus $\gamma=0$ and b = 2, . . . , 9, 12, 15, 20 boundary components, we numerically solve the extremal Steklov problem for the first eigenvalue. The corresponding eigenfunctions generate a free boundary minimal surface, which we display in striking images. For higher eigenvalues, numerical evidence suggests that the maximizers are degenerate, but we compute local maximizers for the second and third eigenvalues with b = 2 boundary components and for the third and fifth eigenvalues with b = 3 boundary components.

## 1. Introduction

Recently, A. Fraser and R. Schoen discovered a rather surprising connection between an extremal Steklov eigenvalue problem and the problem of generating free boundary minimal surfaces in the Euclidean ball [FS11, FS13, FS15]. These findings have been further developed [FTY14, FS19, GL20] and were recently reviewed in [Li19]. In this paper, we develop numerical methods to further investigate this connection. We first briefly review some of these previous results before stating the contributions of the present work.

**The extremal Steklov eigenvalue problem.** Let $(\Sigma,g)$ be a smooth, compact, connected Riemannian surface with nonempty boundary, $\partial\Sigma$. The Steklov eigenproblem on $(\Sigma,g)$ is given by

$$
\begin{alignedat}{2}
\Delta v &= 0 &&\qquad\text{in }\Sigma, \qquad\text{(1a)}\\
\partial_{\nu}v &= \sigma v &&\qquad\text{on }\partial\Sigma. \qquad\text{(1b)}
\end{alignedat}
$$

where $\Delta=|g|^{-\frac12}\partial_i\bigl(|g|^{\frac12}g^{ij}\partial_j\bigr)$ is the Laplace-Beltrami operator and $\partial_\nu$ is the outward normal derivative. The Steklov spectrum is discrete and we enumerate the eigenvalues, counting multiplicity, in increasing order

$$
0 = \sigma_0(\Sigma,g) < \sigma_1(\Sigma,g) \le \sigma_2(\Sigma,g) \le \cdots \to \infty.
$$

Date: July 31, 2020.

2010 Mathematics Subject Classification. 35P05, 35P15, 49Q05, 65N25.

Key words and phrases. Steklov eigenvalue; eigenvalue optimization; free boundary minimal surface.

The Steklov spectrum coincides with the spectrum of the Dirichlet-to-Neumann operator $\Gamma:H^{1/2}(\partial\Sigma)\to H^{-1/2}(\partial\Sigma)$, given by $\Gamma w=\partial_\nu(\mathcal H w)$, where $\mathcal H w$ is the unique harmonic extension of $w\in H^{1/2}(\partial\Sigma)$ to $\Sigma$. The restrictions $\{v_j|_{\partial\Sigma}\}_{j=0}^{\infty}\subset C^\infty(\partial\Sigma)$ form a complete orthonormal basis of $L^2(\partial\Sigma)$. A recent survey on Steklov eigenvalues can be found in [GP17]. Here, for fixed surface $\Sigma$ with genus $\gamma$ and b boundary components, we consider the dependence of the j-th Steklov eigenvalues on the metric, i.e., the mapping $g\mapsto\sigma_j(\Sigma,g)$. It is known that for any smooth Riemannian metric g, we have the following upper bound on the j-th Steklov eigenvalue in terms of the topological invariants $\gamma$ and b,

$$
\sigma_j(\Sigma,g)\,L(\partial\Sigma,g)\le 2\pi(\gamma+b+j-1)\qquad\forall j\in\mathbb N. \tag{2}
$$

Here, $L(\partial\Sigma,g)$ is the length of $\partial\Sigma$ with respect to the metric g. This bound was proven by Weinstock [Wei54] for j = 1, $\gamma=0$, and b = 1; by Fraser and Schoen [FS11] for j = 1 (see also [GP12]); and in generality by Karpukhin [Kar17]. It is then natural to pose the extremal Steklov eigenvalue problem,

$$
\tilde\sigma_j^\star(\gamma,b):=\sup_g\tilde\sigma_j(\Sigma,g),\qquad \tilde\sigma_j(\Sigma,g):=\sigma_j(\Sigma,g)L(\partial\Sigma,g). \tag{3}
$$

where g varies over the class of smooth Riemannian metrics on $\Sigma$. The existence of a smooth maximizer in (3) was established in [FS15, Theorem 1.1] for oriented surfaces of genus 0 with b ≥ 2 boundary components or a Möbius band and in [MP20] for general surfaces for the first (j = 1) eigenvalue.

**Free boundary minimal surfaces.** Denote the closed n-dimensional Euclidean unit ball by Bn := {x ∈ Rn : |x| ≤ 1} and the (n − 1)-dimensional unit sphere by Sn−1 = ∂Bn. Let M ⊂ Bn be a d-dimensional submanifold with boundary ∂M = M ∩ Sn−1. We say that M is a free boundary minimal submanifold in the unit ball if (i) M has zero mean curvature and (ii) M meets Sn−1 orthogonally along ∂M. When d = 2, we call M a free boundary minimal surface in the unit ball or, more simply, a free boundary minimal surface. For a good visual aid to understanding the definition of free boundary minimal surfaces (and a peak at the results of this paper), we recommend the reader take a look at the free boundary minimal surfaces displayed in Figures 13 and 14.

**Fraser and Schoen’s connection.** Fraser and Schoen observed that a d-dimensional submanifold M ⊂ Bn with boundary ∂M = M ∩ Sn−1 is a free boundary minimal surface if and only if the coordinate functions xi, i = 1, . . . , n restricted to M are Steklov eigenfunctions with eigenvalue $\sigma=1$. Furthermore, they showed the following theorem.

Theorem 1.1 ([FS13]). Let $\Sigma$ be a compact surface with boundary. Suppose that $g_0$ is a smooth metric on $\Sigma$ attaining the supremum in (3) for some j ∈ N. Let U be the n-dimensional eigenspace corresponding to $\sigma_j(\Sigma,g_0)$. Then, there exist independent Steklov eigenfunctions u1, . . . , un ∈ U which give a (possibly branched) conformal immersion $u=(u_1,\ldots,u_n):\Sigma\to B^n$ such that $u(\Sigma)$ is a free boundary minimal surface in Bn and, up to rescaling of the metric, u is an isometry on $\partial\Sigma$.

Theorem 1.1 gives a method for using the solution of (3) to compute free boundary minimal surfaces. The simplest such example is the equatorial disk, obtained as the intersection of B3 with any two-dimensional subspace of R3. This can be constructed from Weinstock’s result that inequality in (2) with j = 1, $\gamma=0$, and b = 1 is attained only by the round disk, D [Wei54]. In this case, for the eigenvalue $\tilde\sigma_1(0,1)=2\pi$, we have the two-dimensional eigenspace given by span{x, y}. The equatorial disk is given as the map u: D → R2, defined by u(x, y) = $\begin{pmatrix}x\\y\end{pmatrix}$.

For genus $\gamma=0$ and b = 2 boundary components, the extremal metric is rotationally invariant and the corresponding free boundary minimal surface is the critical catenoid. We will discuss this example further in Section 3. For genus $\gamma=0$ and b ≥ 3 boundary components, the extremal metric is not known explicitly, but it is known that the corresponding free boundary minimal surface is embedded in B3 and star-shaped with respect to the origin [FS13]. In [GL20], the authors used homogenization methods to construct surfaces that have large first Steklov eigenvalue $\tilde\sigma_1$. In particular, free boundary minimal surfaces of genus $\gamma=0$ with particular symmetries (e.g., symmetries of platonic solids) were constructed numerically. The authors proved that the first nonzero Steklov eigenvalue, $\sigma_1$, of these surfaces is 1 and emphasized that it is not known whether these surfaces have extremal first eigenvalues among all surfaces with the same genus and number of boundary components. We will compare our results to these surfaces in Section 5. In [FTY14], Fan, Tam, and Yu extended the study of (3) to higher values of j on the cylinder ($\gamma=0$, b = 2) among rotationally symmetric conformal metrics. They obtained different results for even and odd eigenvalues. They showed that the maximum of the $\tilde\sigma_{2j-1}$, $j\in\mathbb N$ among all rotationally symmetric conformal metrics on the cylinder is achieved by the j-fold covering of the critical catenoid immersed in R3. The maximum of $\tilde\sigma_2$ is not attained. The maximum of the $\tilde\sigma_{2j}$ for $j\ge2$ among all rotationally symmetric conformal metrics on the cylinder is achieved by the j-fold covering of the critical Möbius band. These results will be further discussed in Section 3 and further compared to our computed surfaces in Section 5.

**Results and outline.** In this paper, we develop computational methods for solving the extremal Steklov eigenvalue problem (3) and thus generating free boundary minimal surfaces via Theorem 1.1. This approach is used to realize free boundary minimal surfaces beyond the known examples of equatorial disks, the critical catenoid, the critical Möbius band, and their higher coverings discussed above. In Section 2, we explain how the conformal uniformization of multiply connected domains can be used to significantly reduce the complexity of the general Steklov eigenproblem (1) and extremal Steklov eigenproblem (3). The argument relies on two ingredients: (1) The uniformization result that for a smooth, compact, connected, genus-zero Riemannian surface with b boundary components, $(\Sigma,g)$, there exists a conformal mapping f : $(\Sigma,g)$ → ($\Omega$, $\rho I$), where $\Omega$ is a disk with b − 1 holes and $\rho I$ is a conformally flat metric. (2) The composition v ◦ f of a function v with a conformal map f is harmonic if and only if v is harmonic. Let D = {x ∈ R2 : |x| ≤ 1} be the unit disk and

$$
\Omega_{c,r}=D\setminus\bigcup_{i=1}^{b-1}D_i
$$

be a punctured unit disk with b − 1 holes,

$$
D_i=D(c_i,r_i)=\{x\in\mathbb R^2:|x-c_i|<r_i\},\qquad i=1,\ldots,b-1.
$$

This argument implies that it is sufficient to consider the family of (flat!) Steklov eigenproblems,

$$
\begin{alignedat}{2}
\Delta u &=0 &&\qquad \text{in }\Omega_{c,r}, \qquad\text{(4a)}\\
\partial_nu &=\sigma\rho u &&\qquad \text{on }\partial\Omega_{c,r}. \qquad\text{(4b)}
\end{alignedat}
$$

where $\Delta$ is the Laplacian on $\Omega$, $\partial_n$ is the outward normal derivative, and $\rho$ > 0 is a density function. The extremal Steklov eigenvalue problem (3) for genus $\gamma=0$ is transformed to

$$
\begin{alignedat}{3}
\tilde\sigma_j^\star(\gamma=0,b)&=\max_{c_i,\,r_i,\,\rho} \tilde\sigma_j &&& \qquad\text{(5a)}\\
\text{s.t.}\qquad D_i&\subset D, &&\qquad i=1,\ldots,b-1, \qquad\text{(5b)}\\
D_i\cap D_j&=\varnothing, &&\qquad i\ne j, \qquad\text{(5c)}\\
\rho(x)&\ge0, &&\qquad x\in\partial\Omega_{c,r}. \qquad\text{(5d)}
\end{alignedat}
$$

$\tilde\sigma_j=\sigma_j L$, where $\sigma_j$ is the $j$-th nontrivial eigenvalue satisfying (4), and $L=\int_{\partial\Omega_{c,r}}\rho(x)\,dx$ is the total length of $\partial\Omega_{c,r}$. The first two constraints simply state that the holes are contained in the domain and are pairwise disjoint. In Section 3, we explicitly solve the Steklov eigenvalue problem on a rotationally symmetric annulus (i.e., $\gamma=0$, b = 2, c1 = 0, and $\rho$ constant on each boundary component) and describe the critical catenoid and its higher coverings in detail. These Steklov eigenvalues and corresponding free boundary minimal surfaces will be used to verify our computational methods. In Section 4, we develop numerical methods for computing Steklov eigenvalues satisfying (4) on multiply connected domains, computing the solution to the optimization problem (5), and the computation of free boundary minimal surfaces from the Steklov eigenfunctions. In brief, we use the method of particular solutions to compute Steklov eigenvalues, gradient-based interior point methods for the optimization problem, and compute the mapping to a surface by minimizing a particular energy. These methods build on previous computational methods for extremal eigenvalue problems on Euclidean domains, including minimizing Laplace-Dirichlet eigenvalues over Euclidean domains of fixed volume or perimeter [Oud04, Ost10, AF12, OK13, OK14, AO17, BBG17], maximizing Steklov eigenvalues over two-dimensional Euclidean domains of fixed volume [AKO17, BBG17]. These methods have recently been extended to more general geometric settings. In particular, [KLO17] maximized Laplace-Beltrami eigenvalues over conformal classes of metrics with fixed volume and compact Riemannian surfaces of fixed genus ($\gamma=0$, 1) and volume. In Section 5, we present the results of numerous computations. For genus $\gamma=0$ and b = 2, . . . , 9, 12, 15, 20 boundary components, we numerically solve the extremal Steklov problem (5) for the first eigenvalue. We include figures displaying the optimal punctured disks and three linearlyindependent eigenfunctions associated to the first eigenvalue, as well as tabulate the values of the obtained Steklov eigenvalues. We also plot the associated free boundary minimal surfaces, which are visually striking. Finally, in Section 5, we also present results for maximizing higher eigenvalues. Here, numerical evidence suggests that the maximizers are degenerate, but we compute local maximizers for the second and third eigenvalues with b = 2 boundary components and for the third and fifth eigenvalues with b = 3 boundary components. For brevity, we were only able to report the results for selected values of b and j; the results of additional computations can be found on É. Oudet’s website [Oud20], along with gifs. We conclude in Section 6 with a discussion.

## 2. The Euclidean Steklov eigenproblem

In Section 2.1, we explain how the conformal uniformization of multiply connected domains can be used to significantly reduce the complexity of the general Steklov eigenproblem (1) and extremal Steklov eigenvalue problem (3) to obtain the Euclidean Steklov eigenproblem and (4) and extremal Steklov eigenvalue problem (5), respectively. In Section 2.2, we also compute the eigenvalue derivatives with respect to the density and shape parameters and discuss optimality conditions for the extremal Steklov eigenvalue problem (5).

### 2.1. Conformal uniformization of multiply-connected surfaces and the Steklov eigenproblem

The uniformization theorem for compact, genus-zero Riemann surface without boundary states that such surfaces can be conformally mapped to the Riemann sphere. Here, we use a generalization of this result for multiply-connected surfaces; see [Hen86, Theorem 17.1b], [GL99], [ZYZ+09], and [JGHW18, p.123].

Theorem 2.1 ([GL99]). Suppose $(\Sigma,g)$ is a smooth, compact, connected, genus-zero Riemann surface with b boundary components. Then $\Sigma$ can be conformally mapped to a unit disk with b − 1 circular holes. That is, there exists a punctured unit disk with b−1 holes, $\Omega_{c,r}=D\setminus\bigcup_{i=1}^{b-1}D_i$, and a conformal map f : $(\Sigma,g)$ → $(\Omega_{c,r},\rho I)$, where $\rho I$ is a conformally flat metric. Furthermore, two such mappings differ by a Möbius transformation.

**Remark 2.2.** The uniqueness of the conformal map up to a Möbius transformation means that it is possible to center one of the holes at the origin and center another hole on the positive x-axis. Thus, fixing these three parameters, the dimension of the parameter space of hole centers and radii $\{c_i\}_{i=1}^{b-1}\cup\{r_i\}_{i=1}^{b-1}$, is 1 for b = 2 and 3b − 6 for b ≥ 3, which is the dimension of the conformal module. We now sketch a brief derivation of (4) from (1). Let f : $(\Sigma,g)$ → $(\Omega_{c,r},\rho I)$ be a conformal mapping. It is well-known that v = u◦f : $\Sigma\to$ R is harmonic if and only if u: $\Omega_{c,r}\to$ R is harmonic

[Olv17]. This justifies (4a). We show (4b) on a flat domain for simplicity. Write x = f(z) and v(z) = u (f(z)) = u(x), so that $\nabla_zv(z)=Df(z)^T\nabla_xu(f(z))$. Since $Df(z)\nu(z)=|Df(z)|\,n(f(z))$, we have that

$$
\begin{aligned}
\sigma u(f(z)) &= \sigma v(z)\\
&= \nu^T(z)\nabla_zv(z)\\
&= \nu^T(z)Df(z)^T\nabla_xu(f(z))\\
&= |Df(z)|\,n^T(f(z))\nabla_xu(f(z))\\
&= |Df(z)|\,\partial_nu(f(z)).
\end{aligned}
$$

Thus $\partial_nu(x)=\sigma\rho(x)u(x)$, where $\rho(x)=|Df(f^{-1}(x))|^{-1}=|Dh(x)|$ and $h=f^{-1}$.

Remark 2.2 shows that our parameterization of $\Omega_{c,r}$ is over-complete, as the following example further demonstrates.

**Example 2.3.** Denote $\Omega_1$ as an eccentric annulus with boundaries

$$
|z-c_1|<r_1\qquad\text{and}\qquad|z|<1
$$

and $\Omega_2$ as an concentric annulus $r_2<|x|<1$ where $c_1,r_1,r_2$ are real numbers and $x,z\in\mathbb C$. A conformal mapping h : $\Omega_1$ → $\Omega_2$ is given by

$$
x=f(z)=\frac{z-a}{1-az}
$$

where a and r2 are determined by mapping c1 + r1, c1 − r1 to r2, −r2 and satisfy

$$
a=\frac{1+c_1^2-r_1^2-\sqrt{(1+c_1^2-r_1^2)^2-4c_1^2}}{2c_1},\qquad r_2=\frac{r_1+c_1-a}{1-a(r_1+c_1)}.
$$

In this example, $z=h(x)=\frac{x+a}{1+ax}$, and

$$
\rho(x)=|z_x|=\left|\frac{1-a^2}{(1+ax)^2}\right|.
$$

![Figure 1](steklov_figures/figure_01.png)

**Figure 1.** A conformal mapping from an eccentric annulus to a concentric annulus. See Example 2.3.

In Figure 1, the mapping is shown for $c_1=r_1=\frac14$ and the resulting $a=r_2=2-\sqrt3$. Thus, the eccentric annulus $\Omega_1$ with boundary density $\rho=1$ has the same Steklov spectrum as the concentric annulus $\Omega_2$ with boundary density $\rho(x)$ given above. In particular, this example shows that the decomposition of perturbations of a metric into conformal and non-conformal directions is not equivalent to either changing (c1, r1) or $\rho$, respectively. While changing $\rho$ is a conformal perturbation, a change in (c1, r1) gives a perturbation to the metric that has components in both the conformal and non-conformal directions. The following two examples illustrate what happens to the boundary density $\rho$ when $\Sigma$ becomes “pinched”.

**Example 2.4.** We consider the conformal mapping h: D → $\Omega_\alpha$ from the unit disk |x| ≤ 1 to the Hippopede domain, $\Omega_\alpha$,

$$
h(x)=\frac{2\alpha x}{1+\alpha+(1-\alpha)x^2};
$$

see [GLS16, AK19]. When $\alpha=1$, this is the identity mapping on the unit disk and as $\alpha\to0^+$, it maps a unit disk to two “kissing” disks. In the left and center panels of Figure 2, the mapping is shown for $\alpha=\frac{1}{10}$. Here, we compute,

$$
\rho_\alpha(x)=\left|\frac{2\alpha(1+\alpha-(1-\alpha)x^2)}{(1+\alpha+(1-\alpha)x^2)^2}\right|.
$$

Let $x=e^{i\theta}$. In the right panel of Figure 2, we plot $\rho_\alpha(\theta)$ for $\alpha=\frac{1}{50}$, $\frac{1}{10}$, and $\frac{1}{5}$. We observe that $\rho_\alpha(\theta)$ becomes singular as $\alpha\to0^+$ at $\theta=\frac{\pi}{2}$ and $\frac{3\pi}{2}$. In Example 2.4, the density is singular at two points. The following example illustrates how the density function can become singular at a single point.

**Example 2.5.** We consider a radius r1 := 0.833 disk, $\Omega_1$ = {|x| < r1}, (see Figure 3(c)) and a domain $\Omega_2$ consisting of the union of two disks with radii r1 and 1 and a ‘neck’ of width 2$\alpha$ (see Figure 3(a)). Define the conformal mapping h : $\Omega_1$ → $\Omega_2$ as the composition of the two functions h = h1 ◦ h2, where

$$
z:=h_1(y)=\frac{y-ic}{ay^2+b}+i\alpha c,\qquad y:=h_2(x)=\frac{x/r_1-i(1-\beta)}{1+i(1-\beta)x/r_1}.
$$

![Figure 2](steklov_figures/figure_02.png)

**Figure 2.** A conformal mapping from a Hippopede shape to a unit disk. See Example 2.4.

The constants a, b, c are chosen as

$$
a=\tfrac12(\tfrac1\alpha-\tfrac1{r_1+1}),\qquad b=\tfrac1\alpha-a,\qquad c=\frac{\alpha+4a\alpha-2}{2a\alpha^2},
$$

so that h1 maps 1, i, −1, −i to $\alpha$, 2i, −$\alpha$, −2r1i, respectively. See Figure 3(a) and (b). The constant $\beta$ is chosen so that $\Omega_1$ maps to a unit disk and the zero in $\Omega_1$ maps to −i(1 − $\beta$). See Figure 3(b) and (c). When $\beta$ is small, this function maps points which are uniformly distributed on $\partial\Omega_1$ to points that accumulate near −i on the unit disk. The boundary density, $\rho$, can be obtained via the product rule,

$$
\rho(x)=|h_x|=|h_1'(h_2(x))h_2'(x)|,\qquad\text{for }|x|=r_1.
$$

As shown in Figures 3(d), the density reaches a large value at $\theta=\frac{\pi}{2}$. Figure 3(e) shows the detail profile of the density function about one.

### 2.2. Eigenvalue derivatives with respect to the density and shape parameters

In this section, we consider $\sigma$ and $\tilde\sigma$ = $\sigma L$ as a function of $\rho$ and the shape $\Omega_{c,r}$. We first compute the derivatives with respect to $\rho$.

**Proposition 2.6.** Let $(\sigma,u)$ be a simple Steklov eigenpair, satisfying (4), normalized so that $\int_{\partial\Omega_{c,r}}\rho u^2=1$. Then the functionals $\rho\mapsto\sigma$ and $\rho\mapsto\tilde\sigma$ are Fréchet differentiable with derivatives

$$
\begin{aligned}
\left\langle\frac{\delta\sigma}{\delta\rho},\delta\rho\right\rangle &= -\sigma\int_{\partial\Omega_{c,r}}u^2(x)\delta\rho(x)\,dx, \qquad\text{(6a)}\\
\left\langle\frac{\delta\tilde\sigma}{\delta\rho},\delta\rho\right\rangle &= \sigma\int_{\partial\Omega_{c,r}}\left(1-Lu^2(x)\right)\delta\rho(x)\,dx. \qquad\text{(6b)}
\end{aligned}
$$

**Proof.** We take variations of the formula $\sigma=\int_{\Omega_{c,r}}|\nabla u|^2\,dx$ and use Green’s identity to obtain

$$
\begin{aligned}
\dot\sigma &= 2\int_{\Omega_{c,r}}\nabla u\cdot\nabla\dot u\,dx\\
&= -2\int_{\Omega_{c,r}}\dot u\Delta u\,dx+2\int_{\partial\Omega_{c,r}}\dot u\,u_n\,dx\\
&=2\sigma\int_{\partial\Omega_{c,r}}\rho u\dot u\,dx.
\end{aligned}
$$

![Figure 3](steklov_figures/figure_03.png)

**Figure 3.** A conformal mapping from a disk to a shape which is close to the union of two disks. The choice of parameters are $\alpha$ = 0.2 and $\beta$ = 0.1. See Example 2.5.

From the normalization condition, $\int_{\partial\Omega_{c,r}}\rho u^2\,dx=1$, we obtain

$$
\int_{\partial\Omega_{c,r}}\dot\rho u^2\,dx=-2\int_{\partial\Omega_{c,r}}\rho u\dot u\,dx,
$$

which gives the desired result. The derivative of $\tilde\sigma$ is obtained via $L=\int_{\partial\Omega_{c,r}}\rho\,dx$ and the product rule. ∎ We describe below optimality conditions when the multiplicity of the optimized eigenvalue is greater than one. Our formulation is highly inspired by previous articles [ESI+07, FS15, BO16]. We first need the following regularity result; see [LP15, Theorem 3.2].

**Lemma 2.7.** Let $\sigma(\rho)$ be an eigenvalue of multiplicity $p>1$ of system (4) associated to a smooth domain $\Omega$ with nonnegative boundary density $\rho$. Let $\delta\rho\in L^2(\partial\Omega)$ and consider the eigenvalues associated to the densities $\rho_\varepsilon=\rho+\varepsilon\delta\rho$ for $\varepsilon\in\mathbb R$. There exists $\varepsilon_0>0$ and nontrivial functions $(\sigma_i(\varepsilon))_{1\le i\le p}$ and $(u_i(\varepsilon))_{1\le i\le p}$ analytic on $(-\varepsilon_0,\varepsilon_0)$ such that for all $i=1,\ldots,p$:

- (a) $\sigma_i(0)=\sigma(\rho)$.
- (b) The family $\{u_1(\varepsilon),\ldots,u_p(\varepsilon)\}$ is orthonormal in $L^2(\partial\Omega,\rho_\varepsilon)$.
- (c) Every couple $(\sigma_i(\varepsilon),u_i(\varepsilon))$ is a solution of system (4) for the density $\rho_\varepsilon$.

We can now evaluate directional derivatives based on previous parametrizations:

**Lemma 2.8.** Let $\sigma$ be an eigenvalue of multiplicity $p>1$ of the weighted Steklov system (4) for some nonnegative boundary density $\rho$. Denote by $E_\sigma$ the corresponding eigenspace. Let $\rho_\varepsilon=\rho+\varepsilon\delta\rho$ be a perturbation of $\rho$ for some $\delta\rho\in L^2(\partial\Omega)$. Let $(\sigma_i(\varepsilon))_{1\le i\le p}$ and $(u_i(\varepsilon))_{1\le i\le p}$ be smooth parametrizations as given by Lemma 2.7. Then $\sigma_i'=\left.\frac{d}{d\varepsilon}\sigma_i(\varepsilon)\right|_{\varepsilon=0}$ are the eigenvalues of the quadratic form $q_{\delta\rho}$ defined on $E_\sigma\subset L^2(\partial\Omega,\rho)$ by

$$
q_{\delta\rho}(u)=-\sigma\int_{\partial\Omega}u^2\delta\rho\,dx.
$$

Moreover, the $L^2(\partial\Omega,\rho)$-orthonormal basis $u_1(0),\ldots,u_p(0)$ diagonalizes $q_{\delta\rho}$ on $E_\sigma$.

**Proof.** Let $(\sigma_i(\varepsilon))_{1\le i\le p}$ and $(u_i(\varepsilon))_{1\le i\le p}$ be as in Lemma 2.7. For all $\varepsilon\in(-\varepsilon_0,\varepsilon_0)$, $i=1,\ldots,p$, and $v\in L^2(\partial\Omega,\rho)$, we have from (4) that

$$
\int_\Omega\nabla u_i(\varepsilon)\cdot\nabla v\,dx=\sigma_i(\varepsilon)\int_{\partial\Omega}u_i(\varepsilon)v\rho_\varepsilon\,dx.\tag{7}
$$

Differentiationg this equality with respect to $\varepsilon$ and evaluating at $\varepsilon$ = 0 gives

$$
\int_\Omega\nabla u_i'(0)\cdot\nabla v\,dx=\sigma\int_{\partial\Omega}u_i(0)v\delta\rho\,dx+\sigma\int_{\partial\Omega}u_i'(0)v\rho\,dx+\sigma_i'\int_{\partial\Omega}u_i(0)v\rho\,dx.
$$

Thus, with $v=u_j(0)$ and using (7) replacing $i$ by $j$ and $v$ by $u_i'(0)$, we obtain

$$
\sigma_i'\int_{\partial\Omega}u_i(0)u_j(0)\rho\,dx=-\sigma\int_{\partial\Omega}u_i(0)u_j(0)\delta\rho\,dx.
$$

which exactly proves that $L^2(\partial\Omega,\rho)$-orthonormal basis u1(0), ..., up(0) diagonalizes $q_{\delta\rho}$ on $E_{\sigma}$. Moreover, the $\sigma_i'$ are eigenvalues of this quadratic form. ∎

We can now establish optimality conditions with respect to the boundary density in case of multiple eigenvalues.

**Proposition 2.9.** Let j ≥ 1 and $\Omega$ a smooth domain of $\mathbb R^2$. Assume a nonnegative $\rho\in L^2(\partial\Omega)$ maximizes the product $\sigma_j(\rho)L(\rho)$ among all nonnegative functions of $L^2(\partial\Omega)$ where $L(\rho)=\int_{\partial\Omega}\rho\,dx$ and $\sigma_j(\rho)$ is the j-th eigenvalues of system (4). If $\sigma_j(\rho)$ is of multiplicity p > 1 and $E_{\sigma_j}$ its eigenspace, there exists a basis of p functions u1, . . . , up of $E_{\sigma_j}$ which satisfy

$$
\sum_{i=1}^p u_i(x)^2=1
$$

for all x ∈ $\partial\Omega$.

Proof. The proposition is an almost direct consequence of Lemma 2.8 and of Hahn-Banach separation theorem. Consider the convex hull $K=\operatorname{Co}\{u^2,\,u\in E_{\sigma_j}\}$. We want to prove that the function identically equal to one belongs to K. If it is not the case, by Hahn-Banach theorem applied to the finite dimensional normed vector subspace of $C^1(\partial\Omega)$ spanned by K and 1, there exists a function $\delta\rho\in C^1(\partial\Omega)$ such that $\int_{\partial\Omega}\delta\rho\,dx>0$ and which satisfies, for all $u\in E_{\sigma_j}$,

$$
\int_{\partial\Omega}u^2\delta\rho\,dx\le0.
$$

This last inequality asserts that the quadratic form $q_{\delta\rho}$ on $E_{\sigma_j}$ has nonnegative eigenvalues. Thus, both the $p$ eigenvalues and the weighted length increase in the direction of $\delta\rho$. As a consequence, for $\varepsilon$ small enough, the product of $\sigma_j(\rho+\varepsilon\delta\rho)L(\rho+\varepsilon\delta\rho)$ is strictly greater than $\sigma_j(\rho)L(\rho)$ due to the strict inequality of the separation result, contradicting optimality. ∎

To compute the derivatives of $\sigma$ and $\tilde\sigma$ with respect to the centers c and radii r, we first compute the shape derivative with respect to perturbations of the boundary of $\Omega_{c,r}$. This result extends a result in [DKL14, AKO17, BBG17] to $\rho\ne1$.

**Proposition 2.10.** Consider the perturbation x 7→ x+τv. Then a simple (unit-normalized) Steklov eigenpair $(\sigma,u)$ satisfies the perturbation formula

$$
\sigma'=\int_{\partial\Omega}\left(|\nabla u|^2-2\rho^2\sigma^2u^2-\sigma\kappa\rho u^2\right)(v\cdot\hat n)+\sigma\rho_tu^2(v\cdot\hat t)\,dx.\tag{8}
$$

where n̂ is the outward unit normal vector, t̂ denotes the tangential direction, and where $\kappa$ is the signed curvature of the boundary. We also have $L'=\int_{\partial\Omega}[\kappa\rho(v\cdot\hat n)-\rho_t(v\cdot\hat t)]\,dx$.

Proof. We follow the proof in [AKO17]. Let primes denote the shape derivative. From the identity

$$
\begin{aligned}
\sigma' &= 2\int_\Omega\nabla u\cdot\nabla u'\,dx+\int_{\partial\Omega}|\nabla u|^2(v\cdot\hat n)\,dx &&\text{(shape derivative)} \qquad\text{(9a)}\\
&= -2\int_\Omega(\Delta u)u'\,dx+2\int_{\partial\Omega}u_nu'\,dx+\int_{\partial\Omega}|\nabla u|^2(v\cdot\hat n)\,dx &&\text{(Green's identity)}\qquad\text{(9b)}\\
&=2\sigma\int_{\partial\Omega}\rho uu'\,dx+\int_{\partial\Omega}|\nabla u|^2(v\cdot\hat n)\,dx &&\text{(Equation (4)).}\qquad\text{(9c)}
\end{aligned}
$$

Differentiating the normalization equation, $\int_{\partial\Omega}\rho u^2\,dx=1$, we have that

$$
2\int_{\partial\Omega}\rho uu'\,dx=-\int_{\partial\Omega}\rho' u^2+\left(\partial_n(\rho u^2)+\kappa\rho u^2\right)(v\cdot\hat n)\,dx,
$$

where $\kappa$ is the curvature of the boundary and $\rho'=-\nabla\rho\cdot v$. Extending $\rho$ constantly in the normal direction, we have $\rho'+(v\cdot\hat n)\rho_n=-\rho_t(v\cdot t)$ where t denotes the tangential direction. We then have that

$$
2\int_{\partial\Omega}\rho uu'\,dx=\int_{\partial\Omega}\rho_tu^2(v\cdot t)-\left(2\rho uu_n+\kappa\rho u^2\right)(v\cdot\hat n)\,dx.
$$

Combining this with (9), we obtain the desired result. ∎

Using Proposition 2.10, we can now compute the derivatives of $\sigma$ and $\tilde\sigma$ for the domain $\Omega_{c,r}=D\setminus\bigcup_{i=1}^{b-1}D_i$ with respect to a center $c_i$ and radius $r_i$ of $D_i$ as follows. To compute the derivative with respect to ri, we choose a perturbation v so that

$$
v\cdot\hat n=-1\qquad\text{and}\qquad v\cdot\hat t=0\qquad\text{on }\partial D_i.
$$

Then, noting that $\kappa$ = −1/ri, we obtain

$$
\frac{\partial\sigma}{\partial r_i}=-\int_{\partial D_i}\left(|\nabla u|^2-2\rho^2\sigma^2u^2+\frac\sigma{r_i}\rho u^2\right)\,dx.\tag{10}
$$

To compute the derivative with respect to ci, we take two perturbations v of the form

$$
v\cdot\hat n=\cos\theta,\quad v\cdot\hat t=\sin\theta\quad\text{on }\partial D_i,
\qquad\text{and}\qquad
v\cdot\hat n=\sin\theta,\quad v\cdot\hat t=-\cos\theta\quad\text{on }\partial D_i,
$$

to obtain

$$
\nabla_{c_i}\sigma=\int_{\partial\Omega}\left(|\nabla u|^2-2\rho^2\sigma^2u^2+\frac\sigma{r_i}\rho u^2\right)\begin{pmatrix}\cos\theta\\\sin\theta\end{pmatrix}+\sigma\rho_tu^2\begin{pmatrix}\sin\theta\\-\cos\theta\end{pmatrix}\,dx.\tag{11}
$$

**Remark 2.11.** In [FS15], a detailed study of perturbations to the metric yield two conditions for a maximal Steklov eigenvalue. The first comes from the study of perturbations in “conformal directions” and, as in Proposition 2.9, result in the existence of eigenfunctions {uj}n j=1 such that the map U = [u1| · · · |un]: $\Omega\to B^n$ satisfies U($\partial\Omega$) ⊂ Sn−1. The second condition comes from the study of non-conformal perturbations of the metric and give that the map U : $\Omega\to B^n$ has isothermal coordinates, i.e., satisfies

$$
\begin{aligned}
|\partial_xU|&=|\partial_yU|,\\
\partial_xU\cdot\partial_yU&=0.
\end{aligned}
$$

Since a change in the parameters (c, r) gives a perturbation to the metric that has components in both the conformal and non-conformal directions (see Remark 2.2 and Example 2.3), this second condition is nontrivial to obtain from (10) and (11).

## 3. Steklov eigenvalues of rotationally symmetric annuli and the critical catenoid

Here, we discuss the Steklov eigenvalues of rotationally symmetric annuli, the critical catenoid, and coverings of the critical catenoid. These results are also discussed in [FS11, FTY14] using cylindrical coordinates, but it useful to review these computations and have them written in annular coordinates for comparison and discussion; see also [Mar14, Dit04].

### 3.1. Steklov eigenvalues of rotationally symmetric annuli

Here, for s ∈ (0, 1), we consider the rotationally symmetric annulus,

$$
A_s=\{(r,\theta):r\in[s,1]\},
$$

and explicitly compute Steklov eigenvalues satisfying

$$
\begin{alignedat}{2}[r^{-1}\partial_r(r\partial_r)+r^{-2}\partial_\theta^2]u&=0&&\quad(r,\theta)\in A_s,\qquad\text{(12a)}\\ \partial_\nu u&=\sigma\rho_su&&\quad r=s,\qquad\text{(12b)}\\ \partial_\nu u&=\sigma\rho_1u&&\quad r=1.\qquad\text{(12c)}\end{alignedat}
$$

Note that if $(\sigma,u)$ is an eigenpair satisfying (12) with parameters $(s,\rho_s,\rho_1)$, then for $\alpha>0$, $(\sigma/\alpha,u)$ is an eigenpair satisfying (12) with parameters $(s,\alpha\rho_s,\alpha\rho_1)$. Using separation of variables, we obtain general solutions to the Laplace equation of the form

$$
u(r,\theta)=C_1+C_2\log r+\sum_{k=1}^\infty(C_3r^k+C_4r^{-k})(C_5\cos k\theta+C_6\sin k\theta),
$$

where C1, . . . , C6 are constants. Using the Steklov boundary conditions, we can determine the eigenpairs, $(\sigma,u)$. Of course, there is a trivial eigenvalue, $\sigma_0=0$ with corresponding constant eigenfunction. There is another eigenpair with eigenfunction that is constant in $\theta$, given by

$$
\sigma=\frac{\rho_1+s\rho_s}{\rho_1\rho_ss}\frac1{\log s^{-1}},\qquad u(r,\theta)=1+\sigma\rho_1\log r.
$$

We note that $L=2\pi(\rho_1+s\rho_s)$, so that

$$
\tilde\sigma=\sigma L=2\pi\frac{(\rho_1+s\rho_s)^2}{\rho_1\rho_ss}\frac1{\log s^{-1}}.
$$

For each $k=1,2,\ldots$, there are also eigenfunctions that are oscillatory in $\theta$ of the form

$$
u(r,\theta)=(Ar^k+Br^{-k})\{\cos k\theta,\sin k\theta\}.
$$

![Figure 4](steklov_figures/figure_04.png)

**Figure 4.** (left) Length normalized Steklov eigenvalues of the annulus, As for varying inner radius s. The blue lines represent multiplicity two eigenvalues for different values of k, while the red line represents a multiplicity one eigenvalue. (right) For s = 0.090776, we plot contours of eigenfunctions corresponding to the first Steklov eigenvalue. See Section 3.1.

where A, B are constants. Here, the brackets indicate that we can choose either cos or sin; the corresponding eigenvalue has multiplicity two. Using the boundary conditions we obtain the 2 × 2 generalized eigenproblem,

$$
\begin{pmatrix}k&-k\\-ks^{k-1}&ks^{-k-1}\end{pmatrix}\begin{pmatrix}A\\B\end{pmatrix}=\sigma\begin{pmatrix}\rho_1&\rho_1\\rho_ss^k&\rho_ss^{-k}\end{pmatrix}\begin{pmatrix}A\\B\end{pmatrix}.
$$

This is equivalent to the eigenproblem

$$
\frac{k}{\rho_1s\rho_s\sinh(-k\log s)}\begin{pmatrix}s\rho_ss^{-k}+\rho_1s^k&-s\rho_ss^{-k}-\rho_1s^{-k}\\-s\rho_ss^k-\rho_1s^k&s\rho_ss^k+\rho_1s^{-k}\end{pmatrix}\begin{pmatrix}A\\B\end{pmatrix}=\sigma\begin{pmatrix}A\\B\end{pmatrix},
$$

from which one obtains the real positive eigenvalues

$$
\sigma_{k,\pm}=\frac{k}{2\rho_1s\rho_s}\coth(-k\log s)\left[\rho_1+s\rho_s\pm\sqrt{(\rho_1+s\rho_s)^2-4\rho_1s\rho_s\tanh^2(-k\log s)}\right].
$$

In Figure 4(left), for $\rho_s/\rho_1$ = 11.01609, we display the length-normalized Steklov eigenvalues for various values of s. The eigenvalue corresponding to the radially symmetric eigenfunction is plotted in red. The thin vertical line indicates the value s = 0.090776. For this value of s, the first Steklov eigenvalue has multiplicity three and length-normalized eigenvalue $\tilde\sigma$ = 10.47478. In Figure 4(right), we plot contours of two of the eigenfunctions; the third can be obtained by rotating the image of the lower eigenfunction by $\pi/2$.

### 3.2. Extremal eigenvalues for rotationally symmetric annuli

We consider the extremal eigenvalue problem for rotationally symmetric annuli,

$$
\max_{s,\rho_s,\rho_1}\tilde\sigma_j,\qquad\tilde\sigma_j:=\sigma_jL.\tag{13}
$$

Here, $\sigma_j$ is assumed to satisfy (12).

#### 3.2.1. The first eigenvalue

We first consider j = 1. By the symmetry of $\rho_1$ and $s\rho_s$, we obtain the optimality condition

$$
s\rho_s=\rho_1=:\rho.
$$

In this case, we have the two length-normalized eigenvalues and associated $L^2(\partial\Omega,\rho)$-normalized eigenfunctions

$$
\begin{aligned}\sigma_{1,-}L&=4\pi\frac{1-s}{1+s},&u(r,\theta)&=\frac{1}{\sqrt{2\pi\rho}}\frac{\cosh(\log\frac r{\sqrt s})}{\cosh(\log\sqrt s)}\{\cos\theta,\sin\theta\},\\ \sigma L&=\frac{8\pi}{\log s^{-1}},&u(r,\theta)&=\frac{1}{\sqrt{4\pi\rho}}\frac{\log\frac r{\sqrt s}}{\log\sqrt s}.\end{aligned}
$$

The two values of $\sigma L$ are equal when s is the unique solution of the transcendental equation

$$
\frac{1+s}{1-s}=-\log\sqrt s,\qquad s>0.
$$

The solution is approximately given by s = 0.090776. We now consider the map U : As → B3, defined by

$$
U(r,\theta)=\frac1{\sqrt{\cosh^2(\log\sqrt s)+\log^2\sqrt s}}\begin{pmatrix}\cosh(\log\frac r{\sqrt s})\cos\theta\\cosh(\log\frac r{\sqrt s})\sin\theta\\log\frac r{\sqrt s}\end{pmatrix},\qquad(r,\theta)\in A_s.
$$

Note that this map has coordinates that are linear combinations of the above eigenfunctions. One can check that these are isothermal coordinates, i.e.,

$$
\begin{aligned}|\partial_rU(r,\theta)|^2&=r^{-2}|\partial_\theta U(r,\theta)|^2&&\quad\forall(r,\theta)\in A_s,\\partial_rU(r,\theta)\cdot r^{-1}\partial_\theta U(r,\theta)&=0&&\quad\forall(r,\theta)\in A_s.\end{aligned}
$$

and satisfy U(∂As) ⊂ S2 ⊂ R3, i.e.,

$$
|U(1,\theta)|^2=|U(s,\theta)|^2=1,\qquad\forall\theta\in[0,2\pi].
$$

Furthermore, it is not difficult to check that U(As) is the critical catenoid. That is,

$$
U(A_s)=C_{\alpha^*}
$$

where

$$
C_\alpha=\left\{x\in\mathbb R^3:\sqrt{x_1^2+x_2^2}=\alpha\cosh\left(\frac{x_3}{\alpha}\right)\right\},\qquad\alpha>0,
$$

is a catenoid and the critical catenoid is the catenoid with $\alpha=\alpha^*=\left(\beta^2+\cosh^2\beta\right)^{-1/2}$, where $\beta=-\log\sqrt{s}\approx1.19968$ is the unique solution of $\beta=\coth\beta$. It is known that the critical catenoid is a free boundary minimal surface [FS15].

| $j$ | $\sigma_jL$ | $s$ | $\rho_s/\rho_1$ | Multiplicity |
|---:|---:|---:|---:|---:|
| 1 | 10.4748 | 0.0908 | 11.0161 | 3 |
| 2 | $4\pi$ | 0 | $\infty$ | 3 |
| 3 | 20.9496 | 0.3013 | 3.3180 | 3 |
| 4 | 21.7656 | 0.2679 | 3.7322 | 4 |
| 5 | 31.4243 | 0.4494 | 2.2251 | 3 |
| 6 | 31.9495 | 0.4354 | 2.2988 | 4 |

![Figure 5](steklov_figures/figure_05.png)

**Figure 5.** The length-normalized eigenvalues $\tilde\sigma_j=\sigma_jL$ for $s\in[0.001,0.9]$ and $\rho_s/\rho_1\in[1,15]$, together with their maxima and multiplicities. See Section 3.2.2.

#### 3.2.2. Higher eigenvalues

For larger values of j, we numerically solve (13). In Figure 5, we plot the value of $\tilde\sigma_j$ as a function of s and $\rho_s/\rho_1$ for j = 1, . . . , 6. The maximum value of $\sigma_j$L is indicated and data for the maximum values is also tabulated. Observe that for j = 1, 3, . . . , 6, we have that $s\rho_s$ = $\rho_1$. For odd j = 2m − 1, m ∈ N, from the results of Fan, Tam, and Yu [FTY14], we have that the extremum is attained at the crossings of the two length-normalized eigenvalues with associated $L^2(\partial\Omega,\rho)$-normalized eigenfunctions

$$
\begin{aligned}\sigma_{j,-}L&=4\pi j\frac{1-s^j}{1+s^j},&u(r,\theta)&=\frac{1}{\sqrt{2\pi\rho}}\frac{\cosh(j\log\frac r{\sqrt s})}{\cosh(j\log\sqrt s)}\{\cos j\theta,\sin j\theta\},\\sigma L&=\frac{8\pi}{\log s^{-1}},&u(r,\theta)&=\frac1{\sqrt{4\pi\rho}}\frac{\log\frac r{\sqrt s}}{\log\sqrt s}.\end{aligned}
$$

The two values of $\sigma L$ are equal when s is the unique solution of the transcendental equation

$$
\frac{1+s^j}{1-s^j}=-\log s^{j/2},\qquad s>0.
$$

We obtain $\tilde\sigma_{2m-1}=m\tilde\sigma_1^\star$, for $m\ge1$. The extremal metric is achieved by the m-fold cover of the critical catenoid. For even j, Fan, Tam, and Yu [FTY14] show the following. For j = 2, the extremal value is not attained among rotationally symmetric annuli and for even j ≥ 4, the extremal value is attained. For $m\ge2$, we have $\sigma_{2m}L=4m\pi\tanh\left(\frac{mT_{m,1}(1)}2\right)$, where $T_{m,1}(1)$ is the unique positive root of $m\tanh\frac{ms}{2}\tanh\frac{s}{2}=1$. The extremal metric is achieved by the critical m-Möbius band, which have genus $\gamma$ = 1. These are not in the class of surfaces relevant to our later computational examples.

## 4. Computational Methods

In Section 2, we described how conformal maps could be used to reduce the general Steklov eigenproblem (1) to the Euclidean Steklov eigenproblem (4). In this section, we describe the computational methods used to solve the Euclidean Steklov eigenproblem (4), optimization methods used to solve the extremal eigenvalue problem (3), and methods for computing the minimal surface from the Steklov eigenfunctions.

### 4.1. Solving the Euclidean Steklov eigenproblem (4)

We use the method of particular solutions to solve the Steklov eigenproblem (4). This method for multiply-connected Laplace problems was recently discussed in [Tre18]. The methods rely on the following Theorem. Theorem 4.1 (Logarithmic Conjugation Theorem [Tre18]). Suppose $\Omega$ is a finitely connected region, with K1, . . . , KN denoting the bounded components of the complement of $\Omega$. For each j, let aj be a point in Kj. If u is a real valued harmonic function on $\Omega$, then there exist an analytic function f on $\Omega$ and real numbers c1, . . . , cN such that

$$
u(z)=\operatorname{Re}f(z)+c_1\log|z-a_1|+\cdots+c_N\log|z-a_N|,\qquad\forall z\in\Omega.
$$

Let M ∈ N∗ and consider some fixed punctured disk $\Omega_{c,r}$. Based on Theorem 4.1, we define the finite basis B to approximate solutions of eigenvalue problem (4) as the union of the harmonic rescaled real and imaginary parts of the functions

$$
\mathcal B=\bigcup_{j=0}^M\{z\mapsto z^j\}\ \bigcup_{i=1}^{k-1}\bigcup_{j=1}^M\left\{z\mapsto\frac1{(z-c_i)^j}\right\}\ \bigcup_{i=1}^{k-1}\{z\mapsto\log|z-c_i|\}.\tag{14}
$$

For instance, we rescaled the basis polynomial $\operatorname{Re}\left(\frac1{(z-c_2)^3}\right)$ by a factor $r_2^3$ so that this basis function takes values of order 1 on the second circle. Consider now (pl)1≤l≤L a uniform sampling with respect to arc length of $\partial\Omega_{c,r}$. Using B, we approximate solutions of eigenvalue problem (4b) by the solution of the non symmetric square generalized eigenvalue problem

$$
B^TA\,u_d=\sigma_d B^TB\,u_d.\tag{15}
$$

where $A=\left(\frac{\partial\phi}{\partial n}(p_\ell)\right)_{1\le\ell\le L,\,\phi\in\mathcal B}$ and $B=(\phi(p_\ell))_{1\le\ell\le L,\,\phi\in\mathcal B}$. **Example 4.2.** To illustrate the complexity of the approach to obtain a fine approximation of eigenvalues, we considered a circular domain with four holes and L = 5000 points; see Figure 6(left). We evaluated the first six nontrivial eigenvalues with a high number of B elements for M = 50. In Figure 6(right), you can observe the evolution of the error with respect to M for M taking values from 2 to 10. Taking the converged values as an approximation of the exact ones, in this specific example, it can be observed that with M = 10 the error is already smaller than 10−8. Here, the first nontrivial eigenvalue has multiplicity two, so the curves are almost indistinguishable.

![Figure 6](steklov_figures/figure_06.png)

**Figure 6.** An illustration of the convergence of the eigenvalues with respect to the number of basis functions for a non-simply connected domain. See Example 4.2.

| $j$ | $\alpha=0.1$ | $\alpha=0.06$ | $\alpha=0.04$ | $\alpha=0$ |
|---:|---:|---:|---:|---:|
| 1 | 0.37968380 | 0.32288183 | 0.28797139 | 0 |
| 2 | 1.99258587 | 1.99688224 | 1.99338590 | 2 |
| 3 | 2.02351398 | 2.00917719 | 1.99906424 | 2 |
| 4 | 2.20444005 | 2.66795651 | 2.09627138 | 2 |
| 5 | 2.78126086 | 2.66795651 | 2.60980134 | 2 |
| 6 | 3.99885096 | 3.99479457 | 3.98132439 | 4 |
| 7 | 4.09199872 | 4.03602674 | 4.00214005 | 4 |
| 8 | 4.36831843 | 4.24271684 | 4.18039135 | 4 |
| 9 | 4.95936215 | 4.80367369 | 4.69676874 | 4 |
| 10 | 6.02510373 | 6.00554908 | 6.01439273 | 6 |

**Table 1.** The first ten nontrivial Steklov Eigenvalues, $\sigma_j$, of the Hippopede domain, $\Omega_\alpha$, for $\alpha$ = 0.1, 0.06, 0.04. The last column are the values, known analytically, that appear in the limit as $\alpha\to0$. **Example 4.3.** We now consider a geometric convergence study related to Example 2.4; see also Figure 2. Using the mapping from the unit disk to the Hippopede domain, $\Omega_\alpha$, we study the limit as $\alpha\to0$. Our computations are performed on the unit disk with non-constant density, $\rho$, as given in Example 2.4. In the limit, the density becomes singular, and the purpose of this example is to illustrate that a weakness of our numerical method is that we cannot accurately compute eigenvalues of pinched domains ($\alpha\to0$) or, equivalently, if the density is singular. The results are displayed in Table 4.1. The values for the disjoint union of two radius 0.5 disks, obtained in the limit $\alpha\to0$, are given in the rightmost column of Table 4.1. We note a very slow convergence of the eigenvalues as $\alpha\to0$.

### 4.2. Optimization methods for extremal Steklov eigenvalues (5)

We used gradient-based optimization methods to solve the extremal Steklov eigenvalue problem (5). We first describe our parameterization of the boundary

#### 4.2.1. Parameterizing the geometry

Let $\rho\in L^\infty(\partial\Omega_{c,r})$ be the boundary density and denote the restriction of $\rho$ to the i-th disk boundary by

$$
\rho_i=\rho|_{\partial D(c_i,r_i)},\qquad i=1,\ldots,k-1.
$$

Finally, denote $D_k:=D$ and $\rho_k$ the restriction of $\rho$ to $\partial D_k$. Thus, if $\Omega_{c,r}$ has b boundary components, the geometry is described by the parameters

$$
\{c_i\}_{i=1}^{b-1},\qquad\{r_i\}_{i=1}^{b-1},\qquad\text{and}\qquad\{\rho_i(x)\}_{i=1}^{b}.
$$

Since $\partial D(c_i,r_i)\cong\mathbb S^1$, we expand each $\rho_i$ in the truncated Fourier series

$$
\rho_i(\theta)=A_{i,0}+\sum_{\ell=0}^N\bigl[A_{i,\ell}\cos(\ell\theta)+B_{i,\ell}\sin(\ell\theta)\bigr],\qquad\theta\in[0,2\pi].
$$

From Remark 2.2, it would be possible to center one of the holes at the origin and another on the positive x-axis. However, we found that the representation of the boundary density $\rho$ for finite basis size (finite N) was better without fixing these centers.

#### 4.2.2. Gradient based optimization methods

As in [AKO17], to handle multiple eigenvalues, we trivially transform (5) into the following problem

$$
\begin{alignedat}{2}\max\quad&t&&\qquad\text{(16a)}\\text{s.t.}\quad&t\le\sigma_iL,\quad i=j,j+1,\ldots&&\qquad\text{(16b)}\end{alignedat}
$$

We approximated the positivity constraint $\rho$ ≥ 0 by imposing the positivity on all L sample points,

<!-- The source PDF prints equation (16c) without a comparison sign. -->

$$
\rho(p_\ell)\qquad\ell=1,\ldots,L.\tag{16c}
$$

This approximation leads to linear inequalities with respect to the coefficients (Ai,l, Bi,l) only. We also augment the previous optimization problem with the geometrical constraints in (5) by imposing the (few) quadratic constraints on the variables (ci, ri)1≤i≤k−1:

$$
\begin{alignedat}{2}|c_i|^2&<(1-r_i)^2,&&\qquad i=1,\ldots,k-1,\qquad\text{(16d)}\\|c_i-c_j|^2&>(r_i+r_j)^2,&&\qquad i,j=1,\ldots,k-1,\ j\ne i.\qquad\text{(16e)}\end{alignedat}
$$

Using the derivatives computed in (6), (10), and (11), together with the interior point method implemented in [BNW06], we solved (16). All results of section 5, have been obtained with the following parameters: M = 30 (maximal order of basis elements), L = $10^4$ (number of sampling points) and at most 5,000 iterations to reach a first order optimality condition criteria to a relative precision of $10^{-6}$. Observe that in all cases, we were able to recover the multiplicity three of the optimal eigenvalue up to 6 digits. In our implementation, the computational cost is proportional to the number of connected components of the boundary. For instance, one hour of computation on a standard laptop was required to obtain the desired precision for three boundary components.

### 4.3. Computing the free boundary minimal surface from the Steklov eigenfunctions

At this point we assume that we have successfully solved the extremal Steklov problem (5) and want to use Theorem 1.1 to compute the associated free boundary minimal surface using the Steklov eigenfunctions. Let $\sigma$ denote the optimal eigenvalue and assume that it has multiplicity n. Define the mapping v = [v1, . . . , vn]: $\Omega\to$ Rn, where {vi}n i=1 is some choice of basis for the n-dimensional eigenspace. For $A\in\mathbb R^{n\times n}$, we consider the map $u_A:\Omega\to\mathbb R^n$, defined by

$$
u_A(x)=[v_1(x),\ldots,v_n(x)]A,\qquad x\in\Omega.
$$

We want to identify the matrix A so that the map $u_A=u=[u_1,\ldots,u_n]$ satisfies the spherical and the isothermal coordinate conditions,

$$
\begin{alignedat}{2}|\partial_ru(r,\theta)|^2&=r^{-2}|\partial_\theta u(r,\theta)|^2,&&\quad\forall(r,\theta)\in\Omega_{r,c},\qquad\text{(17a)}\\partial_ru(r,\theta)\cdot r^{-1}\partial_\theta u(r,\theta)&=0,&&\quad\forall(r,\theta)\in\Omega_{r,c}.\qquad\text{(17b)}\end{alignedat}
$$

![Figure 7](steklov_figures/figure_07.png)

**Figure 7.** Optimal disks configurations for 2 to 9 and 12 (last bottom right picture) connected components of the boundary. The red cross indicates the center of the unit disk. To identify the matrix A, so that uA : $\Omega\to$ Rn satisfies (17), we construct the objective function

$$
J(A)=\int_{\partial\Omega}W(u_A(x))\,dx+\int_\Omega\left[\left(|\partial_ru_A(r,\theta)|^2-r^{-2}|\partial_\theta u_A(r,\theta)|^2\right)^2+\left|\partial_ru_A(r,\theta)\cdot r^{-1}\partial_\theta u_A(r,\theta)\right|^2\right]\,dx.\tag{18}
$$

where $W(u)=\frac14(|u|^2-1)^2$. We then minimize $J(A)$ over $A\in\mathbb R^{n\times n}$. In all experiments in section 5, using this selection process, we were able to obtain three eigenfunctions which take values in the sphere on $\partial\Omega$ to an absolute pointwise error bounded by $10^{-3}$. Moreover, since we have a parameterization of the surface, using the well-known analytic formula, we were able to compute the mean curvature of the surfaces, which in all cases was bounded by $10^{-2}$. The mean curvature and the Gaussian curvature are plotted on the free boundary minimal surface at [Oud20]. Additionally, the angle that the boundary makes with the normal vector to the sphere is less than one degree.

![Figure 8](steklov_figures/figure_08.png)

**Figure 8.** Three linearly independent eigenfunctions associated to the first eigenvalue for two and three boundary components.

![Figure 9](steklov_figures/figure_09.png)

**Figure 9.** Three linearly independent eigenfunctions associated to the first eigenvalue for four and five boundary components.

![Figure 10](steklov_figures/figure_10.png)

**Figure 10.** Optimal densities for two and three boundary components.

![Figure 11](steklov_figures/figure_11.png)

**Figure 11.** Optimal densities for four boundary components.

![Figure 12](steklov_figures/figure_12.png)

**Figure 12.** Optimal densities for five boundary components.

![Figure 13](steklov_figures/figure_13.png)

**Figure 13.** Approximation of a minimal surface in the ball with three and four connected components of the boundary.

![Figure 14](steklov_figures/figure_14.png)

**Figure 14.** Approximation of a minimal surface in the ball with five (first row), twelve (second row, two first views) and fifteen connected components of the boundary.

| $b$ | $\tilde\sigma_1$ | Comparison with [GL20] | Boundary-center configuration |
|---:|---:|---|---|
| 2 | 10.4748 | — | (critical catenoid) Digon |
| 3 | 12.0120 | — | equilateral triangle |
| 4 | 13.6676 | $4.3505\pi\approx13.6675$ | regular tetrahedron |
| 5 | 14.4687 | — | triangular bipyramid |
| 6 | 15.4292 | $4.9099\pi\approx15.4249$ | regular octahedron |
| 7 | 15.9520 | — | pentagonal bipyramid |
| 8 | 16.4954 | $5.2282\pi\approx16.4249^*$ | square antiprism (not regular) |
| 9 | 16.9707 | — | triaugmented triangular prism |
| 12 | 18.0687 | $5.7514\pi\approx18.0686$ | regular icosahedron |
| 15 | 18.7934 | — | triangular symmetry |
| 20 | 19.7076 | $6.2299\pi\approx19.5718^*$ | irregular, not dodecahedron |

**Table 2.** For different number of boundary components b, we report the value of the first nontrivial normalized Steklov eigenvalue $\tilde\sigma_1=\sigma_1 L$, the value obtained by [GL20], and the configuration of the centers of the boundary components. For b = 8 and b = 20, our configuration of boundary components differs from [GL20], so the values should not be directly compared (indicated with an asterisk).

![Figure 15](steklov_figures/figure_15.png)

**Figure 15.** Convex polytopes associated to the center of mass of boundary connected components of minimal surfaces in the ball. First row. Four (first plot) and six boundary connected components (the two remaining plots). Second row. Two views of a square antiprism associated to a minimal surface with a boundary made of height connected components and an icosahedron associated to a minimal surface with twelve connected components in its boundary (last plot).

## 5. Numerical solutions of the extremal Steklov eigenvalue problem and the corresponding free boundary minimal surfaces

In this section, we describe the solutions for the extremal Steklov eigenvalue problem (5), for various number of boundary components (BC), b, and eigenvalue number, j, and the corresponding free boundary minimal surfaces (FBMS).

### 5.1. First nontrivial eigenvalue ($k=1$)

We first consider the first nontrivial eigenvalue (k = 1) for varying numbers of BC, b = 2, . . . , 9, 12, 15, 20. In each case, the multiplicity of the extremal eigenvalue is three, as expected [FS15]. In Figure 7, we plot the optimal punctured disks, $\Omega_{c,r}$, for b = 2, . . . , 9 and b = 12 BC. In Figures 8 and 9, we plot three linearly independent eigenfunctions associated to the first eigenvalue on their respective punctured disk for b = 2, 3, 4, 5 BC. For these values of b, the corresponding optimal densities are plotted in Figures 10, 11, and 12. In Figures 13 and 14, we plot the corresponding (approximate) FBMS in the ball for b = 3, 4, 5, 12, 15 BC. In all cases, the BC of the FBMS are positioned at very symmetric locations, as further illustrated in Figure 15. Values of $\tilde\sigma_1$ and additional information about these configurations are recorded in Table 4.3. Additional figures, including gifs, can be found at [Oud20] and were not included here for brevity.

![Figure 16](steklov_figures/figure_16.png)

**Figure 16.** Six linearly independent eigenfunctions associated to the third eigenvalue for three boundary components. We now make a few more detailed remarks for the problem with the various number of BC, b, considered, especially for values of b that are related to the platonic solids. For some values of b, we also compare to the FBMS discussed in [GL20]. For b = 2, we recover the critical catenoid, the known FBMS [FS15] that we also discussed in Section 3. Note that in Figure 7 the hole is centered within the disk and in Figure 10, the density is constant on each BC. The eigenfunctions plotted in Figure 8 exhibit symmetries and are explicitly given in Section 3; see Figure 4(right). For b = 3, the FBMS has BC positioned with centers on an equilateral triangle inscribed on a great circle of the sphere; see Figure 13. Interestingly, the holes in the domain, $\Omega_{c,r}$, are slightly asymmetrically configured; see Figure 7. The densities plotted in Figure 10 do not exhibit symmetry. The eigenfunctions plotted in Figure 8 do not exhibit symmetries, but this could be a result of our (arbitrary) choice within the three dimensional eigenspace. For b = 4, the FBMS has BC positioned with centers at the vertices of a regular tetrahedron; see Figure 13. This is further illustrated in Figure 15, where the BC are overlaid on a regular tetrahedron. A similar minimal surface was computed in [GL20] and the value of $\tilde\sigma_1$ is within 10−4; see Table 4.3. In Figure 7, the holes in the domain, $\Omega_{c,r}$, are slightly asymmetrically configured. In Figure 11, the density on the outer boundary is nearly constant and the densities on the inner boundaries are similar to each other. There is no clear structure to the eigenfunctions plotted in Figure 9. For b = 5, the FBMS has BC positioned with centers at the vertices of a triangular bipyramid; see Figure 14. In Figure 7, the holes in the domain, $\Omega_{c,r}$, are not only asymmetrically configured, but the radii of the holes vary. In Figure 11, the density on the outer boundary is nearly constant and the densities on the inner boundaries are similar to each other. Again, the eigenfunctions plotted in Figure 9 do not appear to be structured. For b = 6, the FBMS has BC positioned with centers at the vertices of a regular octahedron; see Figure 14. This is further illustrated in Figure 15, where the BC are overlaid on a regular octahedron.

![Figure 17](steklov_figures/figure_17.png)

**Figure 17.** Nine first linearly independent eigenfunctions associated to the fifth eigenvalue for three boundary components.

Again, a similar minimal surface was computed in [GL20] and the value of $\tilde\sigma_1$ is within 5 × 10−3; see Table 4.3. In Figure 7, the holes in the domain, $\Omega_{c,r}$, are slightly asymmetrically configured; there is a small hole near the origin and four holes of equal radii roughly centered at the vertices of a square. In Figure 11, the density on the outer boundary is nearly constant and the densities on the inner boundaries are similar to each other. For b = 7, the FBMS has BC positioned at the vertices of a pentagonal bipyramid. Figures of the FBMS can be found at [Oud20]. In Figure 7, the domain, $\Omega_{c,r}$, has a small (uncentered) hole surrounded by five holes. For b = 8, the FBMS has BC positioned at the vertices of a square antiprism; see [Oud20] and Figure 15. Interestingly, we obtain $\tilde\sigma_1$ ≈ 16.4954 for this surface, which is larger than the value obtained for the FBMS with BC at the vertices of a cube, as discussed in [GL20], with value $\tilde\sigma_1$ ≈ 16.4249; see Table 4.3. In Figure 7, the domain, $\Omega_{c,r}$, has three smaller holes surrounded by four larger holes.

![Figure 18](steklov_figures/figure_18.png)

**Figure 18.** Two distinct approximations of a minimal surface in the ball with three connected components of the boundary associated to the third and fifth Steklov eigenvalues. For b = 9, the FBMS has BC positioned at the vertices of a triaugmented triangular prism. Figures of the FBMS can be found at [Oud20]. In Figure 7, the domain, $\Omega_{c,r}$, has three smaller holes surrounded by five larger holes. For b = 12, the FBMS has BC positioned at the vertices of a regular icosahedron; see Figure 14. This is further illustrated in Figure 15, where the BC are overlaid with a regular icosahedron. A similar minimal surface was computed in [GL20] and the value of $\tilde\sigma_1$ is within 10−4; see Table 4.3. In Figure 7, the domain, $\Omega_{c,r}$, have one small uncentered hole, surrounded by five medium-sized holes, surrounded by five larger holes. For b = 15 the FBMS is plotted in Figure 14. The FBMS has BC that are positioned with centers with triangular symmetry. For b = 20 the FBMS has irregularly located BC; a figure can be found at [Oud20]. Interestingly, we obtain $\tilde\sigma_1$ ≈ 19.7076 for this surface, which is larger than the value obtained for the FBMS with BC at the vertices of a regular dodecahedron, as discussed in [GL20], with value $\tilde\sigma_1$ ≈ 19.57189; see Table 4.3. We have observed that the FBMS for b = 8 and 20 do not have BCs centered at the vertices of a platonic solid. It seems that the positions of the BCs are related to the minimizing configurations for Thompson’s problem; known as the Fekete points [Fek23, Bro20]. We note that the FBMS obtained here are closely related to the k-noid surfaces; see [Web20]. It may be appropriate to the FBMS computed here as critical k-noids.

### 5.2. Higher eigenvalues ($j\ge 2$)

Here, we consider the extremal Steklov eigenvalue problem (5) for higher eigenvalues, $\tilde\sigma_j$, $j\ge2$. Less is known in this case and, in particular, the multiplicity of the optimal eigenvalue, and hence the dimension in which the FBMS exists, is unknown.

We recall from [FTY14] (see also Section 3) that maximizing $\sigma_j$ for odd $j$ among rotationally symmetric annuli yields a $(j+1)/2$ covering of the critical catenoid, a FBMS with $b=2$ boundary components and $j$-th normalized Steklov eigenvalue

$$
\tilde\sigma_j=\frac{j+1}{2}\tilde\sigma_1^\star,\qquad j\text{ odd}.
$$

We also recall the result of [FS19, Theorem 5.3] that the degenerate surface consisting of the critical catenoid glued to $j-1$ unit disks is a FBMS with $b=2$ boundary components in $3+2(j-1)$ dimensions with $j$-th normalized Steklov eigenvalue

$$
\tilde\sigma_j=\tilde\sigma_1+(j-1)2\pi.
$$

We first consider $b=2$ BC and eigenvalue $j=2$. In this case, the density $\rho$ on the outer boundary of the punctured disk becomes degenerate and resembles the $\rho$ discussed in Example 2.5 and displayed in Figure 3. We believe that this $\rho$ corresponds to the critical catenoid glued to a disc, but this is difficult to resolve using our numerical method; see Example 4.3. For other higher eigenvalues, we see similar phenomena for some initializations of $\rho$. However, there are a few values of eigenvalue number $j$ and BC $b$ that give interesting local maximizers and are very robust with respect to the initialization.

For $b=2$ BC and $j=3$ eigenvalue, we obtain a double covering of the critical catenoid as obtained by [FTY14]; see [Oud20]. The value obtained is $\tilde\sigma_3=2\tilde\sigma_1^\star\approx20.9496$. This is a local maximizer [FS19, Theorem 5.3]; we can obtain the value $\tilde\sigma_j=\tilde\sigma_1^\star+4\pi\approx23.0412$ by gluing a critical catenoid to two disks.

For $b=3$ BC the FBMS obtained by maximizing the $j=3$ and $j=5$ eigenvalues are displayed in Figure 18. In Figures 16 and 17, the first few eigenfunctions are plotted in the optimal domains, $\Omega_{c,r}$. The eigenvalues obtained are $\tilde\sigma_3=23.6659$ and $\tilde\sigma_5=34.5317$. Note that, again, these are local maximizers since larger eigenvalues can be obtained by gluing two or four balls to the surface attained by maximizing the first eigenvalue with $b=3$ BC, to obtain eigenvalues $\tilde\sigma_3=12.0120+2\cdot2\pi\approx24.5784$ and $\tilde\sigma_5=12.0120+2\cdot4\pi\approx37.1447$.

## 6. Discussion

In this paper, we developed computational methods to maximize the length-normalized $j$-th Steklov eigenvalue, $\tilde\sigma_j(\Sigma,g):=\sigma_j(\Sigma,g)L(\partial\Sigma,g)$ over the class of smooth Riemannian metrics, g on a compact surface, $\Sigma$, with genus $\gamma$ and b boundary components. Our numerical method involves (i) using conformal uniformization of multiply connected domains to avoid explicit parameterization for the class of metrics, (ii) accurately solving a boundary-weighted Steklov eigenvalue problem in multi-connected domains, and (iii) developing gradient-based optimization methods for this non-smooth eigenvalue optimization problem. Using the connection due to Fraser and Schoen [FS15], the solutions to this extremal Steklov eigenvalue problem for various values of b boundary components are used to generate free boundary minimal surfaces. In hindsight, it may have been better to perform these computations on a punctured sphere rather than a punctured disk, as a punctured disk distinguishes one boundary (the ‘outer’ one). In particular, by considering a punctured sphere, it may be that the holes appear more symmetrically than for a punctured disk; see Figure 7. Beyond further exploring higher eigenvalues j and higher numbers of boundary components b, there are a number of interesting extensions of this work. In particular, we would be very interested to compute extremal Steklov eigenvalues on the Möbius band, torus, and other higher

genus surfaces and use the associated eigenfunctions to generate free boundary minimal surfaces. We’re also interested in related extremal eigenvalue problems, involving convex combinations of Steklov eigenvalues or Steklov eigenvalues for the p-Laplacian.

Acknowledgements. The authors would like to thank the Mathematics Division, National Center of Theoretical Sciences, Taipei, Taiwan for hosting a research pair program during June 15-June 30, 2019 to support this project. Chiu-Yen Kao acknowledges partial support from NSF DMS 1818948. Braxton Osting acknowledges partial support from NSF DMS 17-52202. Édouard Oudet acknowledges partial support from CoMeDiC (ANR-15-CE40-0006) and ShapO (ANR-18-CE40-0013). The authors would also like to thank Bruno Colbois, Joel Dahne, Baptiste Devyver, Alexandre Girouard, Mikhail Karpukhin, Jean Lagace and Iosif Polterovich for useful conversations.

## References

[AF12] Pedro RS Antunes and Pedro Freitas. Numerical optimization of low eigenvalues of the dirichlet and

neumann laplacians. Journal of Optimization Theory and Applications, 154(1):235–257, 2012. doi:10. 1007/s10957-011-9983-3.

[AK19] Weaam Alhejaili and Chiu-Yen Kao. Maximal convex combinations of sequential steklov eigenvalues.

Journal of Scientific Computing, 79(3):2006–2026, 2019. doi:10.1007/s10915-019-00925-2.

[AKO17] Eldar Akhmetgaliyev, Chiu-Yen Kao, and Braxton Osting. Computational methods for extremal steklov

problems. SIAM Journal on Control and Optimization, 55(2):1226–1240, 2017. doi:10.1137/16m1067263.

[AO17] Pedro RS Antunes and Edouard Oudet. Numerical minimization of dirichlet laplacian eigenvalues of fourdimensional geometries. SIAM Journal on Scientific Computing, 39(3):B508–B521, 2017. doi:10.1137/

16m1083773.

[BBG17] B. Bogosel, D. Bucur, and A. Giacomini. Optimal shapes maximizing the steklov eigenvalues. SIAM

Journal on Mathematical Analysis, 49(2):1645–1680, 2017. doi:10.1137/16m1075260.

[BNW06] Richard H Byrd, Jorge Nocedal, and Richard A Waltz. Knitro: An integrated package for nonlinear optimization. In Large-scale nonlinear optimization, pages 35–59. Springer, 2006. doi:10.1007/

0-387-30065-1_4.

[BO16] Beniamin Bogosel and Edouard Oudet. Qualitative and numerical analysis of a spectral problem with

perimeter constraint. SIAM Journal on Control and Optimization, 54(1):317–340, 2016. doi:10.1137/ 140999530.

[Bro20] Kevin Brown. Min-energy configurations of electrons on a sphere. http://mathpages.com/home/

kmath005/kmath005.htm, 2020.

[Dit04] Bodo Dittmar. Sums of reciprocal Stekloff eigenvalues. Mathematische Nachrichten, 268(1):44–49, 2004.

doi:10.1002/mana.200310158.

[DKL14] Marc Dambrine, Djalil Kateb, and Jimmy Lamboley. An extremal eigenvalue problem for the Wentzell–

Laplace operator. In Annales de l’Institut Henri Poincare (C) Non Linear Analysis, 2014. doi:10.1016/ j.anihpc.2014.11.002.

[ESI+07] Ahmad El Soufi, Saı̈d Ilias, et al. Domain deformations and eigenvalues of the dirichlet laplacian in a riemannian manifold. Illinois Journal of Mathematics, 51(2):645–666, 2007. doi:10.1215/ijm/1258138436.

[Fek23] Michael Fekete. über die verteilung der wurzeln bei gewissen algebraischen gleichungen mit ganzzahligen

koeffizienten. Mathematische Zeitschrift, 17(1):228–249, 1923. doi:10.1007/bf01504345.

[FS11] Ailana Fraser and Richard Schoen. The first steklov eigenvalue, conformal geometry, and minimal surfaces.

Advances in Mathematics, 226(5):4011–4030, 2011. doi:10.1016/j.aim.2010.11.007.

[FS13] Ailana Fraser and Richard Schoen. Minimal surfaces and eigenvalue problems. Contemporary Mathematics, pages 105–121, 2013. doi:10.1090/conm/599/11927.

[FS15] Ailana Fraser and Richard Schoen. Sharp eigenvalue bounds and minimal surfaces in the ball. Inventiones

mathematicae, 203(3):823–890, 2015. doi:10.1007/s00222-015-0604-x.

[FS19] Ailana Fraser and Richard Schoen. Some results on higher eigenvalue optimization. preprint,

arXiv:1910.03547, 2019.

[FTY14] Xu-Qian Fan, Luen-Fai Tam, and Chengjie Yu. Extremal problems for steklov eigenvalues on annuli. Calculus of Variations and Partial Differential Equations, 54(1):1043–1059, 2014. doi:10.1007/

s00526-014-0816-8.

[GL99] Frederick Gardiner and Nikola Lakic. Quasiconformal Teichmüller Theory. American Mathematical Society, 1999. doi:10.1090/surv/076.

[GL20] Alexandre Girouard and Jean Lagacé. Large steklov eigenvalues via homogenisation on manifolds.

preprint, arXiv:2004.04044, 2020.

[GLS16] Alexandre Girouard, Richard S Laugesen, and BA Siudeja. Steklov eigenvalues and quasiconformal maps

of simply connected planar domains. Archive for Rational Mechanics and Analysis, 219(2):903–936, 2016. doi:10.1007/s00205-015-0912-8.

[GP12] Alexandre Girouard and Iosif Polterovich. Upper bounds for steklov eigenvalues on surfaces. Electronic

Research Announcements in Mathematical Sciences, 19(0):77–85, 2012. doi:10.3934/era.2012.19.77.

[GP17] Alexandre Girouard and Iosif Polterovich. Spectral geometry of the steklov problem. Journal of Spectral

Theory, 7(2):321–359, 2017. doi:10.4171/jst/164.

[Hen86] Peter Henrici. Applied and Computational Complex Analysis. John Wiley & Sons, 1986.

[JGHW18] Miao Jin, Xianfeng Gu, Ying He, and Yalin Wang. Conformal Geometry. Springer International Publishing, 2018. doi:10.1007/978-3-319-75332-4.

[Kar17] Mikhail Karpukhin. Bounds between laplace and steklov eigenvalues on nonnegatively curved manifolds. Electronic Research Announcements in Mathematical Sciences, 24:100–109, 2017. doi:10.3934/

era.2017.24.011.

[KLO17] Chiu-Yen Kao, Rongjie Lai, and Braxton Osting. Maximization of laplace-beltrami eigenvalues on closed

riemannian surfaces. ESAIM: Control, Optimisation and Calculus of Variations, 23(2):685–720, 2017. doi:10.1051/cocv/2016008.

[Li19] Martin Li. Free boundary minimal surfaces in the unit ball: recent advances and open questions. preprint,

arXiv:1907.05053, 2019.

[LP15] Pier Domenico Lamberti and Luigi Provenzano. Viewing the steklov eigenvalues of the laplace operator as

critical neumann eigenvalues. In Trends in Mathematics, pages 171–178. Springer International Publishing, 2015. doi:10.1007/978-3-319-12577-0_21.

[Mar14] Étienne Martel. Le spectre de steklov de la boule trou’ee. Journal du coloque des étudiants de 1er cycle

en mathématiques de l’Université Laval, 2014.

[MP20] Henrik Matthiesen and Romain Petrides. Free boundary minimal surfaces of any topological type in

euclidean balls via shape optimization. preprint, arXiv:2005.06051, 2020.

[OK13] Braxton Osting and Chiu-Yen Kao. Minimal convex combinations of sequential laplace–dirichlet eigenvalues. SIAM Journal on Scientific Computing, 35(3):B731–B750, 2013. doi:10.1137/120881865.

[OK14] Braxton Osting and Chiu-Yen Kao. Minimal convex combinations of three sequential laplacedirichlet eigenvalues. Applied Mathematics & Optimization, 69(1):123–139, 2014. doi:10.1007/

s00245-013-9219-z.

[Olv17] Peter J Olver. Complex analysis and conformal mapping. University of Minnesota, 2017.

[Ost10] Braxton Osting. Optimization of spectral functions of dirichlet–laplacian eigenvalues. Journal of Computational Physics, 229(22):8578–8590, 2010. doi:10.1016/j.jcp.2010.07.040.

[Oud04] Édouard Oudet. Numerical minimization of eigenmodes of a membrane with respect to the domain.

ESAIM: Control, Optimisation and Calculus of Variations, 10(3):315–330, 2004. doi:10.1051/cocv: 2004011.

[Oud20] É. Oudet. personal website. https://www-ljk.imag.fr/membres/Edouard.Oudet/research/

SteklovMin/index_n.php, 2020.

[Tre18] Lloyd N. Trefethen. Series solution of laplace problems. The ANZIAM Journal, 60(1):1–26, 2018. doi:

10.1017/s1446181118000093.

[Web20] Matthias Weber. Bloomington’s virtual minimal surface museum. https://minimal.sitehost.iu.edu/

archive/Spheres/Noids/Jorge-Meeks/web/index.html, 2020.

[Wei54] Robert Weinstock. Inequalities for a classical eigenvalue problem. Indiana University Mathematics Journal, 3(6):745–753, 1954. doi:10.1512/iumj.1954.3.53036.

[ZYZ+09] Wei Zeng, Xiaotian Yin, Min Zhang, Feng Luo, and Xianfeng Gu. Generalized koebe’s method for conformal mapping multiply connected domains. In 2009 SIAM/ACM Joint Conference on Geometric and

Physical Modeling, pages 89–100, 2009. doi:10.1145/1629255.1629267. Department of Mathematical Sciences, Claremont McKenna College, Claremont, CA 91711 E-mail address: ckao@cmc.edu Department of Mathematics, University of Utah, Salt Lake City, UT E-mail address: osting@math.utah.edu LJK, Université Grenoble Alpes, France E-mail address: edouard.oudet@imag.fr
