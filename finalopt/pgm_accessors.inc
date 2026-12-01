    // GAFIS_STRUCTURAL_PGM_ACCESSORS_V1
    // Read-only inspection only: these accessors do not route a query and do
    // not change construction, approximation parameters, or search routines.
    size_t gafis_structural_level_count() const {
        return levels_offsets.empty() ? 0 : levels_offsets.size() - 1;
    }

    static constexpr size_t gafis_structural_segment_bytes() {
        return sizeof(Segment);
    }

    static constexpr size_t gafis_structural_recursive_epsilon() {
        return EpsilonRecursive;
    }

    template<class Visitor>
    void gafis_structural_visit_segments(Visitor&& visitor) const {
        for (size_t level = 0; level + 1 < levels_offsets.size(); ++level) {
            const size_t begin = levels_offsets[level];
            const size_t end = levels_offsets[level + 1];
            for (size_t at = begin; at < end; ++at) {
                const auto& segment = segments[at];
                visitor(level, at - begin, segment.key,
                        static_cast<double>(segment.slope), segment.intercept);
            }
        }
    }

