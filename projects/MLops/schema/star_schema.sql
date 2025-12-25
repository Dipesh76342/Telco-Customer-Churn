-- ------------------ DimDemographic ------------------
CREATE TABLE IF NOT EXISTS DimDemographic (
    demographic_id INT AUTO_INCREMENT PRIMARY KEY,
    gender VARCHAR(10),
    senior_citizen TINYINT,
    partner VARCHAR(10),
    dependents VARCHAR(10)
) ENGINE=InnoDB;

-- ------------------ DimContract ------------------
CREATE TABLE IF NOT EXISTS DimContract (
    contract_id INT AUTO_INCREMENT PRIMARY KEY,
    contract_type VARCHAR(50),
    payment_method VARCHAR(50),
    paperless_billing VARCHAR(10)
) ENGINE=InnoDB;

-- ------------------ DimBilling ------------------
CREATE TABLE IF NOT EXISTS DimBilling (
    billing_id INT AUTO_INCREMENT PRIMARY KEY,
    monthly_charges FLOAT,
    total_charges FLOAT
) ENGINE=InnoDB;

-- ------------------ DimService ------------------
CREATE TABLE IF NOT EXISTS DimService (
    service_id INT AUTO_INCREMENT PRIMARY KEY,
    phone_service VARCHAR(10),
    multiple_lines VARCHAR(50),
    internet_service VARCHAR(50),
    online_security VARCHAR(50),
    online_backup VARCHAR(50),
    device_protection VARCHAR(50),
    tech_support VARCHAR(50),
    streaming_tv VARCHAR(50),
    streaming_movies VARCHAR(50)
) ENGINE=InnoDB;

-- ------------------ FactCustomer ------------------
CREATE TABLE IF NOT EXISTS FactCustomer (
    fact_id INT AUTO_INCREMENT PRIMARY KEY,
    customer_id VARCHAR(50),
    demographic_id INT,
    service_id INT,
    contract_id INT,
    billing_id INT,
    tenure INT,
    churn_flag TINYINT,
    FOREIGN KEY (demographic_id) REFERENCES DimDemographic(demographic_id),
    FOREIGN KEY (service_id) REFERENCES DimService(service_id),
    FOREIGN KEY (contract_id) REFERENCES DimContract(contract_id),
    FOREIGN KEY (billing_id) REFERENCES DimBilling(billing_id)
) ENGINE=InnoDB;
