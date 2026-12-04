// Content-address bindings of the prefix cache, moved out of KVCacheManager (class-size gate).

#include "memory/kv_binding_index.h"

namespace imp {

bool KvBindingIndex::bound_hash(int block_id, size_t* hash) const {
    if (auto p = id_to_hash_.find(block_id); p != id_to_hash_.end()) {
        *hash = p->second;
        return true;
    }
    if (auto s = shadow_id_to_hash_.find(block_id); s != shadow_id_to_hash_.end()) {
        *hash = s->second;
        return true;
    }
    return false;
}

void KvBindingIndex::bind(size_t hash, int block_id) {
    hash_to_id_[hash] = block_id;
    id_to_hash_[block_id] = hash;
    // A shadow of the same hash promoted to primary keeps its serial: its chains stay intact.
    if (auto s = shadow_id_to_hash_.find(block_id); s != shadow_id_to_hash_.end()) {
        const bool same = s->second == hash;
        shadow_id_to_hash_.erase(s);
        if (same && bind_serial_.contains(block_id))
            return;
    }
    bind_serial_[block_id] = next_bind_serial_++;
}

void KvBindingIndex::bind_shadow(size_t hash, int block_id) {
    shadow_id_to_hash_[block_id] = hash;
    bind_serial_[block_id] = next_bind_serial_++;
}

void KvBindingIndex::unbind(int block_id) {
    shadow_id_to_hash_.erase(block_id);
    if (auto it = id_to_hash_.find(block_id); it != id_to_hash_.end()) {
        if (auto h = hash_to_id_.find(it->second); h != hash_to_id_.end() && h->second == block_id)
            hash_to_id_.erase(h);
        id_to_hash_.erase(it);
    }
    bind_serial_.erase(block_id);
    if (auto o = origin_.find(block_id); o != origin_.end()) {
        if (auto r = restored_by_serial_.find(o->second.serial);
            r != restored_by_serial_.end() && r->second == block_id)
            restored_by_serial_.erase(r);
        origin_.erase(o);
    }
}

void KvBindingIndex::erase_primary(size_t hash) {
    auto hit = hash_to_id_.find(hash);
    if (hit == hash_to_id_.end())
        return;
    id_to_hash_.erase(hit->second);
    hash_to_id_.erase(hit);
}

// Erases the hash's entry even when it names another block (the StreamingLLM drop always did).
void KvBindingIndex::erase_primary_of(int block_id) {
    auto hit = id_to_hash_.find(block_id);
    if (hit == id_to_hash_.end())
        return;
    hash_to_id_.erase(hit->second);
    id_to_hash_.erase(hit);
}

void KvBindingIndex::set_origin(int block_id, const KvChainLink& origin) {
    origin_[block_id] = origin;
    restored_by_serial_[origin.serial] = block_id;
}

KvChainLink KvBindingIndex::identity(size_t hash, int block_id) const {
    if (auto o = origin_.find(block_id); o != origin_.end())
        return o->second;
    auto s = bind_serial_.find(block_id);
    return {hash, block_id, s != bind_serial_.end() ? s->second : 0};
}

int KvBindingIndex::device_block_of(const KvChainLink& l) const {
    const auto same = [&](int id) {
        const KvChainLink k = identity(l.hash, id);
        return k.block_id == l.block_id && k.serial == l.serial;
    };
    if (auto hit = hash_to_id_.find(l.hash); hit != hash_to_id_.end() && same(hit->second))
        return hit->second;
    if (auto sh = shadow_id_to_hash_.find(l.block_id);
        sh != shadow_id_to_hash_.end() && sh->second == l.hash && same(l.block_id))
        return l.block_id;
    // Restored from the host tier into another block id, as primary or shadow.
    if (auto r = restored_by_serial_.find(l.serial); r != restored_by_serial_.end() && same(r->second)) {
        const int id = r->second;
        auto p = id_to_hash_.find(id);
        auto sh = shadow_id_to_hash_.find(id);
        if ((p != id_to_hash_.end() && p->second == l.hash) ||
            (sh != shadow_id_to_hash_.end() && sh->second == l.hash))
            return id;
    }
    return -1;
}

}  // namespace imp
