import streamlit as st


def render_landing_page():

    st.markdown("""
    <style>
    .landing-hero {
        text-align: center;
        padding: 40px 20px;
    }

    .landing-hero h1 {
        font-size: 42px;
        font-weight: 800;
        color: #f1f5f9;
    }

    .landing-hero p {
        font-size: 18px;
        color: #94a3b8;
    }

    .feature-card {
        background: linear-gradient(
            135deg, #1e293b, #172337
        );
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 24px;
        min-height: 180px;
        margin-bottom: 15px;
        transition: 0.2s ease;
    }

    .feature-card:hover {
        border-color: #60a5fa;
        transform: translateY(-4px);
    }

    .feature-card h3 {
        color: #f1f5f9;
        font-size: 20px;
    }

    .feature-card p {
        color: #94a3b8;
        font-size: 15px;
    }

    .feature-icon {
        font-size: 32px;
        margin-bottom: 10px;
    }
    </style>

    <div class="landing-hero">
        <h1>Transform Data Into Intelligence</h1>
        <p>
            One unified workspace for your entire
            data science journey.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Upload a CSV or Excel dataset from the "
        "sidebar to get started."
    )

    st.subheader("Explore InsightIQ")

    features = [
        (
            "🧹", "Smart Data Cleaning",
            "Handle missing values, duplicates, "
            "outliers and data transformations."
        ),
        (
            "📋", "Data Profiling",
            "Explore statistical summaries, "
            "data quality and distributions."
        ),
        (
            "📊", "Visual Analytics",
            "Discover trends, correlations "
            "and meaningful business insights."
        ),
        (
            "🧠", "Machine Learning",
            "Train, compare and evaluate "
            "classification and regression models."
        ),
        (
            "🗄️", "SQL Workspace",
            "Explore your dataset using "
            "read-only SQL queries."
        ),
        (
            "🤖", "Hybrid AI Assistant",
            "Ask questions in natural language "
            "using API-free or LLM-powered AI."
        )
    ]

    for start in range(0, len(features), 3):

        columns = st.columns(3)

        for col, feature in zip(
            columns, features[start:start + 3]
        ):
            icon, title, description = feature

            with col:
                st.markdown(f"""
                <div class="feature-card">
                    <div class="feature-icon">
                        {icon}
                    </div>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """, unsafe_allow_html=True)

    st.divider()

    st.subheader("How InsightIQ Works")

    steps = st.columns(4)

    steps[0].metric("Step 01", "Upload")
    steps[1].metric("Step 02", "Clean")
    steps[2].metric("Step 03", "Analyze")
    steps[3].metric("Step 04", "Predict")

    st.divider()

    st.caption(
        "InsightIQ | Intelligent Data Analytics "
        "& Hybrid AI Platform"
    )