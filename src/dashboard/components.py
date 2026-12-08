"""Small reusable Streamlit presentation components."""
from html import escape


def section_heading(st, eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        '<div class="cc-page-heading">'
        f'<div class="cc-eyebrow">{escape(str(eyebrow))}</div>'
        f'<h1>{escape(str(title))}</h1>'
        f'<p>{escape(str(description))}</p></div>',
        unsafe_allow_html=True,
    )


def workspace_header(st, workspace: str, *, api_status: str) -> None:
    """Render the shared application masthead and live API health indicator."""
    state = api_status if api_status in {"online", "offline", "unhealthy"} else "offline"
    label = {"online": "API ONLINE", "unhealthy": "API UNHEALTHY", "offline": "API OFFLINE"}[state]
    st.markdown(
        '<div class="cc-topline"><div class="cc-topline-left">'
        f'<div class="cc-topline-title">CABCAST <span>/</span> {escape(str(workspace))}</div>'
        '</div>'
        f'<div class="cc-status"><i class="cc-dot {state}"></i>{label}</div></div>',
        unsafe_allow_html=True,
    )


def subsection(st, title: str, detail: str | None = None) -> None:
    st.markdown(f'<div class="cc-section-label">{title}</div>', unsafe_allow_html=True)
    if detail:
        st.caption(detail)


def status_panel(st, label: str, value: str, detail: str, *, dark: bool = False,
                 tone: str | None = None) -> None:
    if tone not in {None, "warning", "error"}:
        raise ValueError("tone must be None, 'warning', or 'error'")
    css = "cc-panel-dark" if dark else "cc-panel"
    if tone in {"warning", "error"} and not dark:
        css += " cc-panel-warning"
    st.markdown(
        f'<div class="{css}"><div class="cc-section-label">{escape(str(label))}</div>'
        f'<div class="cc-value">{escape(str(value))}</div><p>{escape(str(detail))}</p></div>',
        unsafe_allow_html=True,
    )
