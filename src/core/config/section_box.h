#pragma once

// A config section held by a never-null, deep-copying pointer, so runtime/config.h names cfg::X
// without its header (B-123): a key added to one section recompiles only the TUs that read it.
// No move members: a move copies, the box is never null. Instantiate members only where T is complete.

#include <memory>

namespace imp::cfg {

template <class T>
class SectionBox {
public:
    SectionBox() : p_(std::make_unique<T>()) {}
    SectionBox(const SectionBox& o) : p_(std::make_unique<T>(*o.p_)) {}
    SectionBox& operator=(const SectionBox& o) {
        if (this != &o)
            *p_ = *o.p_;
        return *this;
    }
    ~SectionBox() = default;

    T* operator->() noexcept { return p_.get(); }
    const T* operator->() const noexcept { return p_.get(); }
    T& operator*() noexcept { return *p_; }
    const T& operator*() const noexcept { return *p_; }

private:
    std::unique_ptr<T> p_;
};

}  // namespace imp::cfg
