    // Passive structural inspection only. Inject immediately before the unique
    // public marker: "    size_t hhh_nodes() const {". No routing/search calls.
    // Node callback: (root-inclusive depth, slot capacity, metadata bytes,
    //                 allocated item-array bytes).
    // Record callback: (key, payload, root-inclusive depth, node slot capacity).
    template<class NodeVisitor, class RecordVisitor>
    void structural_cost_visit(NodeVisitor visit_node,
                               RecordVisitor visit_record) const {
        if (!root) return;
        struct Cursor { const Node* node; size_t depth; };
        std::vector<Cursor> pending{{root, size_t(1)}};
        while (!pending.empty()) {
            const Cursor current = pending.back();
            pending.pop_back();
            const Node* node = current.node;
            const size_t capacity = static_cast<size_t>(node->num_items);
            const size_t metadata = sizeof(Node) +
                size_t(2) * BITMAP_SIZE(node->num_items) * sizeof(bitmap_t);
            visit_node(current.depth, capacity, metadata,
                       capacity * sizeof(Item));
            for (size_t byte = 0; byte < BITMAP_SIZE(node->num_items); ++byte) {
                const size_t first_slot = byte * BITMAP_WIDTH;
                const size_t valid = std::min<size_t>(BITMAP_WIDTH, capacity - first_slot);
                unsigned occupied = unsigned(bitmap_t(~node->none_bitmap[byte]));
                occupied &= (1u << valid) - 1u;
                while (occupied) {
                const unsigned bit = static_cast<unsigned>(__builtin_ctz(occupied));
                occupied &= occupied - 1;
                const size_t slot = first_slot + bit;
                // Enumerate occupied bits rather than testing every empty slot.
                if ((node->child_bitmap[byte] >> bit) & bitmap_t(1)) {
                    pending.push_back({node->items[slot].comp.child,
                                       current.depth + size_t(1)});
                } else {
                    visit_record(node->items[slot].comp.data.key,
                                 node->items[slot].comp.data.value,
                                 current.depth, capacity);
                }
                }
            }
        }
    }

