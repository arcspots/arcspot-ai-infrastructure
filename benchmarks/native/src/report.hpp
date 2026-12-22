#pragma once

#include <string>
#include <vector>

#include "options.hpp"
#include "runner.hpp"
#include "stats.hpp"

namespace arcspot {

struct CaseSummary {
    Summary prompt_tokens_per_second;
    Summary generation_tokens_per_second;
    Summary ttft_seconds;
    Summary inter_token_seconds;
    Summary cached_ttft_seconds;
};

CaseSummary summarize_case(const CaseResult & result);

std::string json_report(const Options & options, const ModelInfo & model, int threads,
                        const std::vector<CaseResult> & results);
std::string table_header();
std::string table_row(const CaseResult & result);

}  // namespace arcspot
