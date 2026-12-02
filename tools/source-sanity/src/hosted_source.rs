//! Admission for complete source checks in GitHub Actions.

#[expect(
    clippy::redundant_pub_crate,
    reason = "Hosted check admission is shared only with the binary that includes it."
)]
pub(super) fn admitted() -> bool {
    let Ok(reference) = std::env::var("GITHUB_REF") else {
        return false;
    };
    std::env::var("GITHUB_ACTIONS").as_deref() == Ok("true")
        && (reference == "refs/heads/main"
            || (reference.starts_with("refs/heads/")
                && std::env::var("GITHUB_EVENT_NAME").as_deref() == Ok("workflow_dispatch")))
}
