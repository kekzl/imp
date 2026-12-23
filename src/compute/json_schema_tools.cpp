// Tool-call schemas: one root per tool list (JSON envelope or XML body) over parse_json_schema trees, each
// tool's $defs hoisted into the root under "<tool>/<def>".

#include "compute/json_schema.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace imp {

// Rewrite every REF in the subtree whose ref_name is a key in `rename` to the
// mapped name. Used to namespace a tool's hoisted $defs (#1002 stage 2).
static void rewrite_refs(SchemaNode* node, const std::map<std::string, std::string>& rename) {
    if (!node)
        return;
    if (node->type == SchemaType::REF) {
        auto it = rename.find(node->ref_name);
        if (it != rename.end())
            node->ref_name = it->second;
    }
    (void)for_each_schema_child(node, [&rename](SchemaNode* child) {
        rewrite_refs(child, rename);
        return true;
    });
}

// Shared per-tool loop: parses each tool's schema, hoists its $defs into
// root->defs under "<tool>/<def>", returns false if any tool is unenforceable.
// xml: names/keys are UNQUOTED in tags, so enum params or '<','>','\n' have no XML form.
static bool xml_tag_name_ok(const std::string& s) { return s.find_first_of("<>\n") == std::string::npos; }

// Can a tool's resolved parameter schema bind an arguments body in this dialect?
// #1729: a free-form object (no properties, free keys) only in JSON: XML renders keys as tags. A
// zero-arg tool (additionalProperties false) is `{}` / `<function=NAME>\n</function>` in both;
// declining it dropped tool_choice "required" with get_time to the prompt hint on Qwen4 (0/12).
static bool tool_params_enforceable(const SchemaNode* res, bool xml) {
    if (res && res->type == SchemaType::ENUM)
        return !xml && res->has_enum();
    return res && res->type == SchemaType::OBJECT &&
           (!res->properties.empty() || !res->additional_properties || !xml);
}

static bool collect_tool_defs(const std::vector<std::pair<std::string, std::string>>& tools, SchemaNode* root,
                              std::vector<std::string>& names, bool xml) {
    for (auto& [name, params_json] : tools) {
        if (name.empty())
            return false;
        if (xml && !xml_tag_name_ok(name))
            return false;
        auto params = parse_json_schema(params_json);
        const SchemaNode* res = params ? resolve_schema_ref(params.get(), params.get()) : nullptr;
        if (!tool_params_enforceable(res, xml))
            return false;
        if (xml) {
            for (auto& [key, _] : res->properties)
                if (!xml_tag_name_ok(key))
                    return false;
        }
        // #1002 stage 2: hoist per-tool $defs into TOOL_CALL root (schema_constrain.cu
        // resolves REFs only there). "<tool>/<def>" keys contain '/', which no other
        // name can, so they never collide; "#" self-refs rewrite to the tool name.
        if (!params->defs.empty()) {
            std::map<std::string, std::string> rename;
            rename["#"] = name;
            for (auto& [def_name, def_schema] : params->defs)
                rename[def_name] = std::string(name).append("/").append(def_name);
            rewrite_refs(params.get(), rename);  // recurses into params->defs too
            for (auto& [def_name, def_schema] : params->defs)
                root->defs.emplace_back(std::string(name).append("/").append(def_name),
                                        std::move(def_schema));
            params->defs.clear();
        }
        names.push_back(name);
        root->defs.emplace_back(name, std::move(params));
    }
    return true;
}

std::unique_ptr<SchemaNode> build_tool_call_schema(
    const std::vector<std::pair<std::string, std::string>>& tools) {
    if (tools.empty())
        return nullptr;

    auto root = std::make_unique<SchemaNode>();
    root->type = SchemaType::TOOL_CALL;
    root->required = {"name", "arguments"};
    root->additional_properties = false;

    std::vector<std::string> names;
    if (!collect_tool_defs(tools, root.get(), names, /*xml=*/false))
        return nullptr;

    auto name_enum = std::make_unique<SchemaNode>();
    name_enum->type = SchemaType::ENUM;
    name_enum->enum_values = std::move(names);

    root->properties.emplace_back("name", std::move(name_enum));
    // "arguments" placeholder — resolved dynamically against defs via the
    // frame's chosen_tool (schema_constrain.cu, SchemaType::TOOL_CALL).
    auto args_placeholder = std::make_unique<SchemaNode>();
    args_placeholder->type = SchemaType::OBJECT;
    root->properties.emplace_back("arguments", std::move(args_placeholder));
    return root;
}

std::unique_ptr<SchemaNode> build_xml_tool_call_schema(
    const std::vector<std::pair<std::string, std::string>>& tools) {
    if (tools.empty())
        return nullptr;

    auto root = std::make_unique<SchemaNode>();
    root->type = SchemaType::XML_TOOL_CALL;
    root->additional_properties = false;

    std::vector<std::string> names;
    if (!collect_tool_defs(tools, root.get(), names, /*xml=*/true))
        return nullptr;

    // The tool name lives in the <function=NAME> tag — an unquoted enum on the
    // root itself; parameter keys/required come from defs[chosen_tool].
    root->enum_values = std::move(names);
    return root;
}

std::unique_ptr<SchemaNode> build_bare_args_schema(const std::string& params) {
    auto parsed = parse_json_schema(params);
    // The XML-body gate: an object with properties or a zero-arg `{}`; no free-form object, no enum.
    if (!parsed || !tool_params_enforceable(resolve_schema_ref(parsed.get(), parsed.get()), /*xml=*/true))
        return nullptr;
    return parsed;
}

}  // namespace imp
