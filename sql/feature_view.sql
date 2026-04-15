-- ============================================================================
-- Churnwise — feature view
-- Single source of truth for the training matrix. All feature logic lives here
-- so Python never silently diverges from what the warehouse produces.
--
-- Placeholders substituted at runtime by snowflake_elt.py:
--   {{RAW_TABLE}}      source table loaded from the local CSV
--   {{FEATURE_VIEW}}   destination view name
-- ============================================================================

CREATE OR REPLACE VIEW {{FEATURE_VIEW}} AS
WITH cleaned AS (
    SELECT
        customerID                                                  AS customer_id,

        -- TotalCharges arrives as VARCHAR with blanks for brand-new customers.
        -- Don't impute with global median — that leaks. Handle downstream.
        TRY_TO_NUMBER(TRIM(TotalCharges))                           AS total_charges_raw,
        TRY_TO_NUMBER(MonthlyCharges)                               AS monthly_charges,
        COALESCE(TRY_TO_NUMBER(tenure), 0)                          AS tenure,
        COALESCE(TRY_TO_NUMBER(SeniorCitizen), 0)                   AS senior_citizen,

        IFF(UPPER(gender)           = 'MALE', 1, 0)                 AS is_male,
        IFF(UPPER(Partner)          = 'YES',  1, 0)                 AS has_partner,
        IFF(UPPER(Dependents)       = 'YES',  1, 0)                 AS has_dependents,
        IFF(UPPER(PhoneService)     = 'YES',  1, 0)                 AS phone_service,
        IFF(UPPER(PaperlessBilling) = 'YES',  1, 0)                 AS paperless_billing,
        IFF(UPPER(Churn)            = 'YES',  1, 0)                 AS churn,

        MultipleLines, InternetService, OnlineSecurity, OnlineBackup,
        DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
        Contract, PaymentMethod
    FROM {{RAW_TABLE}}
),
imputed AS (
    -- For tenure-0 customers missing TotalCharges, best estimate is
    -- monthly_charges * tenure (= 0), falling back to monthly_charges.
    SELECT
        *,
        COALESCE(
            total_charges_raw,
            monthly_charges * NULLIF(tenure, 0),
            monthly_charges
        ) AS total_charges
    FROM cleaned
),
engineered AS (
    SELECT
        *,
        -- Business ratios. Normalise for customer age so the model sees
        -- behaviour, not just seniority.
        DIV0(total_charges, NULLIF(tenure, 0))                      AS avg_monthly_spend,
        monthly_charges - DIV0(total_charges, NULLIF(tenure, 0))    AS spend_trend,
        IFF(tenure <= 6, 1, 0)                                      AS is_new_customer,
        IFF(tenure >= 60, 1, 0)                                     AS is_loyal_customer,
        -- How many optional services the customer carries — a density signal
        -- that correlates with stickiness.
        (IFF(OnlineSecurity   = 'Yes', 1, 0) +
         IFF(OnlineBackup     = 'Yes', 1, 0) +
         IFF(DeviceProtection = 'Yes', 1, 0) +
         IFF(TechSupport      = 'Yes', 1, 0) +
         IFF(StreamingTV      = 'Yes', 1, 0) +
         IFF(StreamingMovies  = 'Yes', 1, 0))                       AS num_addon_services
    FROM imputed
)
SELECT
    customer_id,
    churn,

    -- Numerics
    tenure, monthly_charges, total_charges, avg_monthly_spend,
    spend_trend, num_addon_services,

    -- Binaries
    senior_citizen, is_male, has_partner, has_dependents,
    phone_service, paperless_billing, is_new_customer, is_loyal_customer,

    -- Native SQL one-hot encoding (drop_first style: baseline categories omitted)
    IFF(MultipleLines    = 'Yes',                       1, 0) AS multiplelines_yes,
    IFF(MultipleLines    = 'No phone service',          1, 0) AS multiplelines_nophone,

    IFF(InternetService  = 'Fiber optic',               1, 0) AS internet_fiber,
    IFF(InternetService  = 'No',                        1, 0) AS internet_none,

    IFF(OnlineSecurity   = 'Yes',                       1, 0) AS online_security_yes,
    IFF(OnlineBackup     = 'Yes',                       1, 0) AS online_backup_yes,
    IFF(DeviceProtection = 'Yes',                       1, 0) AS device_protection_yes,
    IFF(TechSupport      = 'Yes',                       1, 0) AS tech_support_yes,
    IFF(StreamingTV      = 'Yes',                       1, 0) AS streaming_tv_yes,
    IFF(StreamingMovies  = 'Yes',                       1, 0) AS streaming_movies_yes,

    IFF(Contract         = 'One year',                  1, 0) AS contract_one_year,
    IFF(Contract         = 'Two year',                  1, 0) AS contract_two_year,

    IFF(PaymentMethod    = 'Electronic check',          1, 0) AS pay_electronic_check,
    IFF(PaymentMethod    = 'Mailed check',              1, 0) AS pay_mailed_check,
    IFF(PaymentMethod    = 'Bank transfer (automatic)', 1, 0) AS pay_bank_transfer,
    IFF(PaymentMethod    = 'Credit card (automatic)',   1, 0) AS pay_credit_card
FROM engineered
WHERE monthly_charges IS NOT NULL;
