//! Report a failed control together with a failed restore of the published wheel.
use super::Result;

/// A restore failure alone would hide which control failed first, so keep both.
pub fn join(controls: Result<()>, restore: Result<()>) -> Result<()> {
    match (controls, restore) {
        (Err(control), Err(restore)) => {
            Err(format!("control failed: {control}; restore also failed: {restore}").into())
        }
        (controls, restore) => restore.and(controls),
    }
}

#[cfg(test)]
mod tests {
    use super::join;

    #[test]
    fn neither_failure_hides_the_other() {
        let text = |controls, restore| join(controls, restore).unwrap_err().to_string();
        assert!(join(Ok(()), Ok(())).is_ok());
        assert_eq!(text(Err("mutant".into()), Ok(())), "mutant");
        assert_eq!(text(Ok(()), Err("install".into())), "install");
        assert_eq!(
            text(Err("mutant".into()), Err("install".into())),
            "control failed: mutant; restore also failed: install"
        );
    }
}
