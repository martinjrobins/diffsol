use diffsol_la::error::LaError;
use diffsol_nl::error::NlError;
use thiserror::Error;

/// Re-export of the non-linear solver error type, which now lives in the
/// [`diffsol_nl`] crate.
pub use diffsol_nl::error::NonLinearSolverError;

/// Custom error type for diffsol
///
/// This error type is used to wrap all possible errors that can occur when using diffsol
#[derive(Error, Debug, Clone)]
pub enum DiffsolError {
    #[error("Linear algebra error: {0}")]
    LaError(#[from] LaError),
    #[error("Non-linear solver error: {0}")]
    NonLinearSolverError(#[from] NonLinearSolverError),
    #[error("ODE solver error: {0}")]
    OdeSolverError(#[from] OdeSolverError),
    #[error("DiffSL Parser error: {0}")]
    DiffslParserError(String),
    #[error("DiffSL Compiler error: {0}")]
    DiffslCompilerError(String),
    #[error("Error: {0}")]
    Other(String),
}

impl From<NlError> for DiffsolError {
    fn from(e: NlError) -> Self {
        match e {
            NlError::NonLinearSolverError(e) => DiffsolError::NonLinearSolverError(e),
            NlError::LaError(e) => DiffsolError::LaError(e),
            NlError::Other(s) => DiffsolError::Other(s),
        }
    }
}

/// Possible errors that can occur when solving an ODE
#[derive(Debug, Error, Clone)]
pub enum OdeSolverError {
    #[error(
        "Stop time = {} is less than current state time = {}",
        stop_time,
        state_time
    )]
    StopTimeBeforeCurrentTime { stop_time: f64, state_time: f64 },
    #[error("Mass matrix not supported for this solver")]
    MassMatrixNotSupported,
    #[error("Mass matrix has a non-zero entry at ({row}, {col}) in the row or column of an algebraic state (a zero on the diagonal). This form of mass matrix is not supported")]
    MassMatrixAlgebraicOffDiagonal { row: usize, col: usize },
    #[error("Stop time is at the current state time")]
    StopTimeAtCurrentTime,
    #[error("A stop time cannot be set with a fixed step size (OdeSolverOptions::fixed_step): use step()")]
    StopTimeWithFixedStep,
    #[error("Interpolation vector is not the correct length, expected {expected}, got {found}")]
    InterpolationVectorWrongSize { expected: usize, found: usize },
    #[error("Batch count does not match, expected {expected}, got {found}")]
    BatchCountMismatch { expected: usize, found: usize },
    #[error("Interpolation time is after current time")]
    InterpolationTimeAfterCurrentTime,
    #[error("Interpolation time is not within the current step. Step size is zero after calling state_mut()")]
    InterpolationTimeOutsideCurrentStep,
    #[error("Interpolation time is greater than current time")]
    InterpolationTimeGreaterThanCurrentTime,
    #[error("State not set")]
    StateNotSet,
    #[error("Sensitivity solve failed")]
    SensitivitySolveFailed,
    #[error("No step has been taken to differentiate")]
    NoStepToDifferentiate,
    #[error("Second-order step derivatives need a step with forward sensitivities")]
    NoStepSensitivities,
    #[error("Step derivatives need the main equations to be integrated")]
    StepDifferentiationNotSupported,
    #[error(
        "Step derivative lanes mismatch: {what} has {found} lanes, expected {expected} (the solver state has {state_lanes})"
    )]
    StepDifferentiationBatchMismatch {
        what: &'static str,
        found: usize,
        expected: String,
        state_lanes: usize,
    },
    #[error("Step derivative size mismatch: {what} has {found}, expected {expected}")]
    StepDifferentiationSizeMismatch {
        what: &'static str,
        found: String,
        expected: String,
    },
    #[error(
        "Too many nonlinear solver failures within one step ({num_failures}) at time = {time}"
    )]
    TooManyNonlinearSolverFailures { time: f64, num_failures: usize },
    #[error("Exceeded maximum number of error test failures ({num_failures}) at time = {time}")]
    TooManyErrorTestFailures { time: f64, num_failures: usize },
    #[error("Reached maximum number of timesteps ({num_steps}) at time = {time}")]
    TooManyTimesteps { time: f64, num_steps: usize },
    #[error("Step size is too small at time = {time}")]
    StepSizeTooSmall { time: f64 },
    #[error("Sensitivity requested but equations do not support it")]
    SensitivityNotSupported,
    #[error("A reset operator requires a root operator to propagate sensitivities")]
    ResetRequiresRootOperator,
    #[error("Failed to get mutable reference to equations. If there is a solver created with this problem, call solver.take_state() to release the problem")]
    FailedToGetMutableReference,
    #[error("Builder error: {0}")]
    BuilderError(String),
    #[error("State is not consistent with the problem equations")]
    StateProblemMismatch,
    #[error("t_eval must be increasing and all values must be greater than or equal to the current time")]
    InvalidTEval,
    #[error("Sundials error: {0}")]
    SundialsError(String),
    #[error("Problem not set")]
    ProblemNotSet,
    #[error("Jacobian not available")]
    JacobianNotAvailable,
    #[error("Invalid Tableau: {0}")]
    InvalidTableau(String),
    #[error("Error: {0}")]
    Other(String),
}

#[macro_export]
macro_rules! non_linear_solver_error {
    ($variant:ident) => {
        $crate::DiffsolError::from($crate::error::NonLinearSolverError::$variant)
    };
    ($variant:ident, $($arg:tt)*) => {
        $crate::DiffsolError::from($crate::error::NonLinearSolverError::$variant($($arg)*))
    };
}

#[macro_export]
macro_rules! ode_solver_error {
    ($variant:ident) => {
        $crate::DiffsolError::from($crate::error::OdeSolverError::$variant)
    };
    ($variant:ident, $($arg:tt)*) => {
        $crate::DiffsolError::from($crate::error::OdeSolverError::$variant($($arg)*.to_string()))
    };
}

#[macro_export]
macro_rules! other_error {
    ($msg:expr) => {
        $crate::DiffsolError::Other($msg.to_string())
    };
}
