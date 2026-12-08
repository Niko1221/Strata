#include "strata/opt/execution_policy.hpp"

#include <stdexcept>

#include "strata/opt/policies/greedy_policy.hpp"
#include "strata/opt/policies/hybrid_policy.hpp"
#include "strata/opt/policies/milp_policy.hpp"
#include "strata/opt/policies/mpc_policy.hpp"
#include "strata/opt/policies/oracle_policy.hpp"
#include "strata/opt/policies/strata_original_policy.hpp"

namespace strata::opt {

std::unique_ptr<ExecutionPolicy> create_policy(PolicyType type, const PolicyConfig& config) {
    switch (type) {
        case PolicyType::STRATA_ORIGINAL: return std::make_unique<StrataOriginalPolicy>(config);
        case PolicyType::GREEDY:          return std::make_unique<GreedyPolicy>(config);
        case PolicyType::MILP:            return std::make_unique<MILPPolicy>(config);
        case PolicyType::MPC:             return std::make_unique<MPCPolicy>(config);
        case PolicyType::HYBRID:          return std::make_unique<HybridPolicy>(config);
        case PolicyType::ORACLE:          return std::make_unique<OraclePolicy>(config);
    }
    throw std::invalid_argument("Unknown PolicyType");
}

std::unique_ptr<ExecutionPolicy> create_policy_by_name(const std::string& name, const PolicyConfig& config) {
    if (name == "strata_original" || name == "original") return create_policy(PolicyType::STRATA_ORIGINAL, config);
    if (name == "greedy") return create_policy(PolicyType::GREEDY, config);
    if (name == "milp") return create_policy(PolicyType::MILP, config);
    if (name == "mpc") return create_policy(PolicyType::MPC, config);
    if (name == "hybrid") return create_policy(PolicyType::HYBRID, config);
    if (name == "oracle") return create_policy(PolicyType::ORACLE, config);
    throw std::invalid_argument("Unknown policy name: " + name);
}

}  // namespace strata::opt
