use crate::{DiffsolError, OdeSolverOptions, Scalar};

pub(crate) fn limit_timestep<T: Scalar>(
    current_h: T,
    factor: T,
    maximum: T,
) -> Result<T, DiffsolError> {
    if maximum.is_nan() || maximum <= T::zero() {
        return Err(DiffsolError::Other("max_timestep must be positive".into()));
    }
    let h = current_h * factor;
    Ok(if h.abs() > maximum {
        h.signum() * maximum
    } else {
        h
    })
}

pub trait OdeSolverConfig<T> {
    fn as_base_ref(&self) -> OdeSolverConfigRef<'_, T>;
    fn as_base_mut(&mut self) -> OdeSolverConfigMut<'_, T>;
}
pub struct OdeSolverConfigRef<'a, T> {
    pub maximum_number_timesteps: &'a usize,
    pub minimum_timestep: &'a T,
    pub maximum_timestep: &'a T,
    pub maximum_error_test_failures: &'a usize,
    pub maximum_timestep_growth: &'a T,
    pub minimum_timestep_shrink: &'a T,
}

pub struct OdeSolverConfigMut<'a, T> {
    pub maximum_number_timesteps: &'a mut usize,
    pub minimum_timestep: &'a mut T,
    pub maximum_timestep: &'a mut T,
    pub maximum_error_test_failures: &'a mut usize,
    pub maximum_timestep_growth: &'a mut T,
    pub minimum_timestep_shrink: &'a mut T,
}

#[derive(Debug, Clone)]
pub struct BdfConfig<T> {
    pub maximum_number_timesteps: usize,
    pub minimum_timestep: T,
    pub maximum_timestep: T,
    pub maximum_error_test_failures: usize,
    pub maximum_newton_fails: usize,
    pub maximum_timestep_growth: T,
    pub minimum_timestep_growth: T,
    pub maximum_timestep_shrink: T,
    pub minimum_timestep_shrink: T,
}

impl<T: Scalar> OdeSolverConfig<T> for BdfConfig<T> {
    fn as_base_ref(&self) -> OdeSolverConfigRef<'_, T> {
        OdeSolverConfigRef {
            maximum_number_timesteps: &self.maximum_number_timesteps,
            minimum_timestep: &self.minimum_timestep,
            maximum_timestep: &self.maximum_timestep,
            maximum_error_test_failures: &self.maximum_error_test_failures,
            maximum_timestep_growth: &self.maximum_timestep_growth,
            minimum_timestep_shrink: &self.minimum_timestep_shrink,
        }
    }

    fn as_base_mut(&mut self) -> OdeSolverConfigMut<'_, T> {
        OdeSolverConfigMut {
            maximum_number_timesteps: &mut self.maximum_number_timesteps,
            minimum_timestep: &mut self.minimum_timestep,
            maximum_timestep: &mut self.maximum_timestep,
            maximum_error_test_failures: &mut self.maximum_error_test_failures,
            maximum_timestep_growth: &mut self.maximum_timestep_growth,
            minimum_timestep_shrink: &mut self.minimum_timestep_shrink,
        }
    }
}

impl<T: Scalar> BdfConfig<T> {
    pub fn new(ode_options: &OdeSolverOptions<T>) -> Self {
        Self {
            maximum_number_timesteps: ode_options.max_number_timesteps,
            minimum_timestep: ode_options.min_timestep,
            maximum_timestep: ode_options.max_timestep,
            maximum_error_test_failures: ode_options.max_error_test_failures,
            maximum_newton_fails: ode_options.max_nonlinear_solver_failures,
            maximum_timestep_growth: ode_options
                .max_timestep_growth
                .unwrap_or_else(|| T::from_f64(2.0).unwrap()),
            minimum_timestep_growth: ode_options
                .min_timestep_growth
                .unwrap_or_else(|| T::from_f64(2.0).unwrap()),
            maximum_timestep_shrink: ode_options
                .max_timestep_shrink
                .unwrap_or_else(|| T::from_f64(0.9).unwrap()),
            minimum_timestep_shrink: ode_options
                .min_timestep_shrink
                .unwrap_or_else(|| T::from_f64(0.5).unwrap()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SdirkConfig<T> {
    pub maximum_number_timesteps: usize,
    pub minimum_timestep: T,
    pub maximum_timestep: T,
    pub maximum_error_test_failures: usize,
    pub maximum_timestep_growth: T,
    pub minimum_timestep_growth: T,
    pub minimum_timestep_shrink: T,
    pub maximum_timestep_shrink: T,
    pub maximum_newton_fails: usize,
}

impl<T: Scalar> SdirkConfig<T> {
    pub fn new(ode_options: &OdeSolverOptions<T>) -> Self {
        Self {
            maximum_number_timesteps: ode_options.max_number_timesteps,
            minimum_timestep: ode_options.min_timestep,
            maximum_timestep: ode_options.max_timestep,
            maximum_error_test_failures: ode_options.max_error_test_failures,
            maximum_timestep_growth: ode_options
                .max_timestep_growth
                .unwrap_or_else(|| T::from_f64(2.0).unwrap()),
            minimum_timestep_growth: ode_options
                .min_timestep_growth
                .unwrap_or_else(|| T::from_f64(2.0).unwrap()),
            maximum_timestep_shrink: ode_options
                .max_timestep_shrink
                .unwrap_or_else(|| T::from_f64(0.9).unwrap()),
            minimum_timestep_shrink: ode_options
                .min_timestep_shrink
                .unwrap_or_else(|| T::from_f64(0.5).unwrap()),
            maximum_newton_fails: ode_options.max_nonlinear_solver_failures,
        }
    }
}

impl<T: Scalar> OdeSolverConfig<T> for SdirkConfig<T> {
    fn as_base_ref(&self) -> OdeSolverConfigRef<'_, T> {
        OdeSolverConfigRef {
            maximum_number_timesteps: &self.maximum_number_timesteps,
            minimum_timestep: &self.minimum_timestep,
            maximum_timestep: &self.maximum_timestep,
            maximum_error_test_failures: &self.maximum_error_test_failures,
            maximum_timestep_growth: &self.maximum_timestep_growth,
            minimum_timestep_shrink: &self.minimum_timestep_shrink,
        }
    }

    fn as_base_mut(&mut self) -> OdeSolverConfigMut<'_, T> {
        OdeSolverConfigMut {
            maximum_number_timesteps: &mut self.maximum_number_timesteps,
            minimum_timestep: &mut self.minimum_timestep,
            maximum_timestep: &mut self.maximum_timestep,
            maximum_error_test_failures: &mut self.maximum_error_test_failures,
            maximum_timestep_growth: &mut self.maximum_timestep_growth,
            minimum_timestep_shrink: &mut self.minimum_timestep_shrink,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExplicitRkConfig<T> {
    pub maximum_number_timesteps: usize,
    pub minimum_timestep: T,
    pub maximum_timestep: T,
    pub maximum_error_test_failures: usize,
    pub maximum_timestep_growth: T,
    pub minimum_timestep_growth: T,
    pub minimum_timestep_shrink: T,
    pub maximum_timestep_shrink: T,
}

impl<T: Scalar> ExplicitRkConfig<T> {
    pub fn new(ode_options: &OdeSolverOptions<T>) -> Self {
        Self {
            maximum_number_timesteps: ode_options.max_number_timesteps,
            minimum_timestep: ode_options.min_timestep,
            maximum_timestep: ode_options.max_timestep,
            maximum_error_test_failures: ode_options.max_error_test_failures,
            maximum_timestep_growth: ode_options
                .max_timestep_growth
                .unwrap_or_else(|| T::from_f64(2.0).unwrap()),
            minimum_timestep_growth: ode_options
                .min_timestep_growth
                .unwrap_or_else(|| T::from_f64(1.0).unwrap()),
            maximum_timestep_shrink: ode_options
                .max_timestep_shrink
                .unwrap_or_else(|| T::from_f64(1.0).unwrap()),
            minimum_timestep_shrink: ode_options
                .min_timestep_shrink
                .unwrap_or_else(|| T::from_f64(0.5).unwrap()),
        }
    }
}

impl<T: Scalar> OdeSolverConfig<T> for ExplicitRkConfig<T> {
    fn as_base_ref(&self) -> OdeSolverConfigRef<'_, T> {
        OdeSolverConfigRef {
            maximum_number_timesteps: &self.maximum_number_timesteps,
            minimum_timestep: &self.minimum_timestep,
            maximum_timestep: &self.maximum_timestep,
            maximum_error_test_failures: &self.maximum_error_test_failures,
            maximum_timestep_growth: &self.maximum_timestep_growth,
            minimum_timestep_shrink: &self.minimum_timestep_shrink,
        }
    }

    fn as_base_mut(&mut self) -> OdeSolverConfigMut<'_, T> {
        OdeSolverConfigMut {
            maximum_number_timesteps: &mut self.maximum_number_timesteps,
            minimum_timestep: &mut self.minimum_timestep,
            maximum_timestep: &mut self.maximum_timestep,
            maximum_error_test_failures: &mut self.maximum_error_test_failures,
            maximum_timestep_growth: &mut self.maximum_timestep_growth,
            minimum_timestep_shrink: &mut self.minimum_timestep_shrink,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::limit_timestep;

    #[test]
    fn max_timestep_must_be_positive() {
        for maximum in [0.0, -1.0, f64::NAN] {
            assert!(limit_timestep(1.0, 1.0, maximum).is_err());
        }
    }
}
