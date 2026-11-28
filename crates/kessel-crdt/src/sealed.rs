//! The seal on the engine's own public traits. Code outside the crate can use them but not
//! implement them, so a method added to one later is not a breaking change.

/// Implemented only inside this crate. A supertrait of every sealed public trait.
pub trait Sealed {}
