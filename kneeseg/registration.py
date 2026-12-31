try:
    from pycpd import RigidRegistration, DeformableRegistration
except ImportError:
    RigidRegistration = None
    DeformableRegistration = None

def register_points(source, target, method='rigid', max_iterations=100):
    """
    Registers source points to target points using Coherent Point Drift (pycpd).
    method: 'rigid' or 'deformable'.
    """
    if method == 'rigid':
        if RigidRegistration is None:
            raise ImportError("pycpd is required for point-set registration (pip install pycpd).")
        reg = RigidRegistration(X=target, Y=source, max_iterations=max_iterations)
        result, _ = reg.register()
        return result
    elif method == 'deformable':
        if DeformableRegistration is None:
            raise ImportError("pycpd is required for point-set registration (pip install pycpd).")
        reg = DeformableRegistration(X=target, Y=source, max_iterations=max_iterations)
        result, _ = reg.register()
        return result
    else:
        raise ValueError(f"Unsupported registration method '{method}'. Expected 'rigid' or 'deformable'.")
