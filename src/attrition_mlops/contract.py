import pandera.pandas as pa

NUMERIC = [
    "age",
    "job_level",
    "monthly_income",
    "stock_option_level",
    "salary_hike_pct",
    "years_at_company",
    "total_working_years",
    "years_since_promotion",
    "num_prior_companies",
    "commute_minutes",
    "overtime_hours_per_week",
    "business_travel_days_per_year",
    "training_hours",
    "manager_support_score",
    "burnout_score",
    "engagement_score",
    "work_life_balance_score",
    "performance_rating",
    "last_review_score",
    "perceived_ai_job_risk",
]

CATEGORIES = {
    "gender": ["Female", "Male", "Non-binary", "Prefer not to say"],
    "marital_status": ["Divorced", "Married", "Single"],
    "education_level": ["Bachelors", "High School", "Masters", "PhD"],
    "department": [
        "Customer Support",
        "Engineering",
        "Finance",
        "Human Resources",
        "Marketing",
        "Operations",
        "Research & Development",
        "Sales",
    ],
    "job_role": [
        "Account Executive",
        "Accountant",
        "Content Strategist",
        "Customer Success Manager",
        "Data Engineer",
        "Engineering Manager",
        "Finance Manager",
        "Financial Analyst",
        "Growth Manager",
        "HR Business Partner",
        "HR Manager",
        "Marketing Specialist",
        "Operations Analyst",
        "Operations Manager",
        "Product Researcher",
        "Program Manager",
        "QA Engineer",
        "R&D Manager",
        "Recruiter",
        "Research Scientist",
        "Sales Development Rep",
        "Sales Manager",
        "Software Engineer",
        "Support Specialist",
        "Support Team Lead",
    ],
    "work_mode": ["Hybrid", "Onsite", "Remote"],
}

UPPER_LIMITS = {
    "age": 100,
    "job_level": 10,
    "monthly_income": 100_000,
    "stock_option_level": 5,
    "salary_hike_pct": 100,
    "years_at_company": 60,
    "total_working_years": 65,
    "years_since_promotion": 60,
    "num_prior_companies": 30,
    "commute_minutes": 240,
    "overtime_hours_per_week": 80,  # High enough to allow 1.25x drift (~42 hrs)
    "business_travel_days_per_year": 365,
    "training_hours": 500,
    "manager_support_score": 10,
    "burnout_score": 10,
    "engagement_score": 10,
    "work_life_balance_score": 10,
    "performance_rating": 5,
    "last_review_score": 10,
    "perceived_ai_job_risk": 10,
}

columns = {
    c: pa.Column(
        float,
        checks=[pa.Check.ge(0), pa.Check.le(UPPER_LIMITS[c])],
        coerce=True,
    )
    for c in NUMERIC
}
columns.update({c: pa.Column(str, pa.Check.isin(v)) for c, v in CATEGORIES.items()})
columns["id"] = pa.Column(int, unique=True)
columns["uses_ai_tools_at_work"] = pa.Column(bool)
columns["attrition"] = pa.Column(str, pa.Check.isin(["Yes", "No"]))

schema = pa.DataFrameSchema(columns, strict=True)


def validate(batch):
    return schema.validate(batch, lazy=True)
