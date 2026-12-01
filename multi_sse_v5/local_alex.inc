public:
  size_t op_local_replace(const std::vector<V>& shadows) {
    using Node=AlexNode<T,P>;
    auto collect=[&](auto&& self,Node* node,std::vector<V>& values)->void {
      if(node->is_leaf_) {
        auto* leaf=static_cast<data_node_type*>(node);
        typename data_node_type::const_iterator_type it(leaf,0);
        for(;!it.is_end();it++) values.emplace_back(it.key(),it.payload());
      } else {
        auto* m=static_cast<model_node_type*>(node);
        for(int i=0;i<m->num_children_;) {
          auto* child=m->children_[i];self(self,child,values);
          do{++i;}while(i<m->num_children_&&m->children_[i]==child);
        }
      }
    };
    auto erase=[&](auto&& self,Node* node)->void {
      if(!node->is_leaf_) {
        auto* m=static_cast<model_node_type*>(node);
        for(int i=0;i<m->num_children_;) {
          auto* child=m->children_[i];
          do{++i;}while(i<m->num_children_&&m->children_[i]==child);
          self(self,child);
        }
      }
      delete_node(node);
    };
    std::map<Node*,std::vector<V>> groups;
    auto* parent=root_node_->is_leaf_?nullptr:static_cast<model_node_type*>(root_node_);
    for(auto value:shadows) {
      Node* target=root_node_;
      if(parent) {
        int slot=std::max(0,std::min(parent->num_children_-1,parent->model_.predict(value.first)));
        target=parent->children_[slot];
      }
      groups[target].push_back(value);
    }
    for(auto& group:groups) {
      Node* old=group.first;std::vector<V> values;collect(collect,old,values);
      values.insert(values.end(),group.second.begin(),group.second.end());
      std::sort(values.begin(),values.end(),[](const V&a,const V&b){return a.first<b.first;});
      if(values.size()>size_t(INT32_MAX*data_node_type::kInitDensity_-2))
        throw std::runtime_error("Local merged ALEX leaf too large");
      int slots=std::max(derived_params_.max_data_node_slots,
                        int(std::ceil(values.size()/data_node_type::kInitDensity_))+1);
      auto* fresh=new(data_node_allocator().allocate(1)) data_node_type(old->level_,slots,key_less_,allocator_);
      fresh->bulk_load(values.data(),int(values.size()),nullptr,false);
      fresh->compute_expected_cost(0);fresh->duplication_factor_=old->duplication_factor_;
      if(parent) {
        for(int i=0;i<parent->num_children_;++i)if(parent->children_[i]==old)parent->children_[i]=fresh;
      } else {root_node_=fresh;superroot_->children_[0]=fresh;}
      erase(erase,old);
    }
    if(!groups.empty()) {
      stats_.num_keys+=shadows.size();link_all_data_nodes();
      stats_.num_data_nodes=stats_.num_model_nodes=0;
      for(NodeIterator it(this);!it.is_end();it.next()) {
        if(it.current()->is_leaf_)++stats_.num_data_nodes;else ++stats_.num_model_nodes;
      }
    }
    return groups.size();
  }
