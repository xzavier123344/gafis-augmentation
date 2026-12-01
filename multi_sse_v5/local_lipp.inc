public:
    // Exact disjoint ORIGINAL-subtree replay, matching the historical FB
    // positive mechanism. A plan supplies only stable fences and original
    // levels; shadow records come from the separately validated physical input.
    // Format: little-endian uint64 magic, count, then (lo, hi, level) triples.
    // This is offline reconstruction, NOT a bounded-maintenance claim.
    size_t op_original_subtree_replace(const std::vector<V>& shadows,const char* filename) {
        struct plan_region {uint64_t lo,hi,level;};
        std::ifstream file(filename,std::ios::binary|std::ios::ate);
        if(!file) throw std::runtime_error("Cannot open PLAFI_LOCAL_PLAN");
        auto bytes=file.tellg();file.seekg(0);
        auto word=[&]()->uint64_t {
            unsigned char data[8];file.read(reinterpret_cast<char*>(data),8);
            if(!file) throw std::runtime_error("Truncated PLAFI local-span plan");
            uint64_t value=0;for(unsigned i=0;i<8;++i)value|=uint64_t(data[i])<<(8*i);
            return value;
        };
        if(bytes<16 || word()!=0x504c4146494c5031ULL)
            throw std::runtime_error("Invalid PLAFI local-span plan magic");
        uint64_t count=word();
        if(count>uint64_t(INT32_MAX) || uint64_t(bytes)!=16+24*count)
            throw std::runtime_error("Invalid PLAFI local-span plan length");
        std::vector<plan_region> plans;plans.reserve(size_t(count));
        for(uint64_t i=0;i<count;++i) {
            plan_region p{word(),word(),word()};
            if(p.lo>=p.hi || p.hi==UINT64_MAX || p.level<2 || p.level>uint64_t(INT32_MAX))
                throw std::runtime_error("Invalid original-subtree fences/level");
            if(!plans.empty() && p.lo<=plans.back().hi)
                throw std::runtime_error("PLAFI original-subtree regions must be sorted and disjoint");
            plans.push_back(p);
        }
        if(plans.empty()) {
            if(!shadows.empty())throw std::runtime_error("Empty local-span plan does not cover shadow keys");
            return 0;
        }
        using token=std::pair<uint64_t,std::pair<uint64_t,uint64_t>>;
        struct node_ref {Node* parent=nullptr;Node* node=nullptr;int slot=0;};
        std::map<token,size_t> requested;
        for(size_t i=0;i<plans.size();++i)
            requested.emplace(token{plans[i].level,{plans[i].lo,plans[i].hi}},i);
        std::vector<node_ref> resolved(plans.size());
        struct bounds {bool valid=false;bool has_child=false;uint64_t lo=0,hi=0;};
        auto visit=[&](auto&& self,Node* node,Node* parent,int slot,uint64_t level)->bounds {
            bounds result;
            for(int i=0;i<node->num_items;++i)if(!BITMAP_GET(node->none_bitmap,i)) {
                bounds child;
                if(BITMAP_GET(node->child_bitmap,i)) {
                    result.has_child=true;
                    child=self(self,node->items[i].comp.child,node,i,level+1);
                } else {child.valid=true;child.lo=child.hi=node->items[i].comp.data.key;}
                if(child.valid) {
                    if(!result.valid){result.valid=true;result.lo=child.lo;}
                    result.hi=child.hi;
                }
            }
            // Exact original native subtree, not an arbitrary key interval or
            // renamed root-child rebuild. The NEW auto protocol also permits
            // terminal collision nodes; historical FB required has_child.
            if(parent && result.valid) {
                auto found=requested.find(token{level,{result.lo,result.hi}});
                if(found!=requested.end()) {
                    auto& ref=resolved[found->second];
                    if(ref.node)throw std::runtime_error("Ambiguous original subtree in local-span plan");
                    ref={parent,node,slot};
                }
            }
            return result;
        };
        visit(visit,root,nullptr,0,1);
        for(const auto& ref:resolved)if(!ref.node)
            throw std::runtime_error("Local-span plan does not match an original native subtree");
        std::vector<std::vector<V>> grouped(plans.size());
        size_t position=0;uint64_t previous=0;bool have_previous=false;
        for(const auto& value:shadows) {
            if(value.second!=0 || (have_previous && value.first<=previous))
                throw std::runtime_error("Local shadow records must be sorted unique keys with zero payload");
            previous=value.first;have_previous=true;
            while(position<plans.size() && value.first>plans[position].hi)++position;
            if(position==plans.size() || value.first<=plans[position].lo || value.first>=plans[position].hi)
                throw std::runtime_error("Local-span plan does not cover a shadow key strictly inside its fences");
            grouped[position].push_back(value);
        }
        auto collect=[&](auto&& self,Node* node,std::vector<V>& values)->void {
            for(int i=0;i<node->num_items;++i)if(!BITMAP_GET(node->none_bitmap,i)) {
                if(BITMAP_GET(node->child_bitmap,i))self(self,node->items[i].comp.child,values);
                else values.emplace_back(node->items[i].comp.data.key,node->items[i].comp.data.value);
            }
        };
        for(size_t i=0;i<plans.size();++i) {
            const auto& p=plans[i];auto ref=resolved[i];std::vector<V> old;
            collect(collect,ref.node,old);
            if(old.empty() || old.front().first!=p.lo || old.back().first!=p.hi)
                throw std::runtime_error("Original subtree fence validation failed");
            if(old.size()+grouped[i].size()>size_t(INT32_MAX))
                throw std::runtime_error("Reconstructed subtree exceeds native count");
            std::vector<V> values;values.reserve(old.size()+grouped[i].size());
            auto less=[](const V&a,const V&b){return a.first<b.first;};
            std::merge(old.begin(),old.end(),grouped[i].begin(),grouped[i].end(),std::back_inserter(values),less);
            for(size_t j=1;j<values.size();++j)if(values[j-1].first>=values[j].first)
                throw std::runtime_error("Local shadow key collided with an original record");
            std::vector<T> keys;std::vector<P> payload;keys.reserve(values.size());payload.reserve(values.size());
            for(const auto& value:values){keys.push_back(value.first);payload.push_back(value.second);}
            Node* fresh=build_tree_bulk(keys.data(),payload.data(),int(keys.size()));
            ref.parent->items[ref.slot].comp.child=fresh;
            destroy_tree(ref.node);destory_pending();
        }
        // Preserve subtree sizes throughout the unchanged routing tree. This
        // offline traversal is accounted in build cost, not claimed to be local.
        auto sizes=[&](auto&& self,Node* node)->int {
            int total=0;
            for(int i=0;i<node->num_items;++i)if(!BITMAP_GET(node->none_bitmap,i))
                total+=BITMAP_GET(node->child_bitmap,i)?self(self,node->items[i].comp.child):1;
            node->size=node->build_size=total;return total;
        };
        sizes(sizes,root);
        return plans.size();
    }
    size_t op_local_replace(const std::vector<V>& shadows) {
        if(const char* filename=std::getenv("PLAFI_LOCAL_PLAN"))
            if(*filename)return op_original_subtree_replace(shadows,filename);
        // Offline level-2 reconstruction; the root routing model is unchanged.
        std::map<int,std::vector<V>> groups;
        for (const auto& value:shadows) groups[PREDICT_POS(root,value.first)].push_back(value);
        size_t repairs=0;
        for (auto& entry:groups) {
            int slot=entry.first; std::vector<V> values;
            bool child=BITMAP_GET(root->child_bitmap,slot);
            Node* old=child?root->items[slot].comp.child:nullptr;
            auto collect=[&](auto&& self,Node* n)->void {
                for(int i=0;i<n->num_items;++i) if(!BITMAP_GET(n->none_bitmap,i)) {
                    if(BITMAP_GET(n->child_bitmap,i)) self(self,n->items[i].comp.child);
                    else values.emplace_back(n->items[i].comp.data.key,n->items[i].comp.data.value);
                }
            };
            if(child) collect(collect,old);
            else if(!BITMAP_GET(root->none_bitmap,slot))
                values.emplace_back(root->items[slot].comp.data.key,root->items[slot].comp.data.value);
            values.insert(values.end(),entry.second.begin(),entry.second.end());
            std::sort(values.begin(),values.end(),[](const V&a,const V&b){return a.first<b.first;});
            if(values.size()==1) {
                root->items[slot].comp.data.key=values[0].first;
                root->items[slot].comp.data.value=values[0].second;
            } else {
                std::vector<T> keys;std::vector<P> payload;
                for(auto value:values){keys.push_back(value.first);payload.push_back(value.second);}
                auto* fresh=build_tree_bulk(keys.data(),payload.data(),int(keys.size()));
                root->items[slot].comp.child=fresh;BITMAP_SET(root->child_bitmap,slot);
            }
            BITMAP_CLEAR(root->none_bitmap,slot);
            if(old){destroy_tree(old);destory_pending();}
            ++repairs;
        }
        root->size+=int(shadows.size());root->build_size=root->size;
        return repairs;
    }
private:
