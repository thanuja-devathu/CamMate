CREATE TABLE monitoring.instance_lease (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    token UUID NOT NULL
);
