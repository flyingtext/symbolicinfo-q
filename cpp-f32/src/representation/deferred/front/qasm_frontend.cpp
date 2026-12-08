#include "carrier/common/execution/progress.hpp"
#include "carrier/representation/deferred/front/qasm_frontend.hpp"
#include "carrier/representation/deferred/front/gate_library.hpp"
#include <algorithm>
#include <boost/math/constants/constants.hpp>
#include <cctype>
#include <cmath>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>

namespace carrier {
std::string_view qasm_log_level_name(QasmLogLevel level) {
    switch(level) {
    case QasmLogLevel::error: return "ERROR";
    case QasmLogLevel::warn: return "WARN";
    case QasmLogLevel::info: return "INFO";
    case QasmLogLevel::debug: return "DEBUG";
    case QasmLogLevel::trace: return "TRACE";
    }
    return "?";
}
std::optional<QasmLogLevel> parse_qasm_log_level(std::string_view s) {
    if(s=="error" || s=="quiet") return QasmLogLevel::error;
    if(s=="warn" || s=="warning") return QasmLogLevel::warn;
    if(s=="info") return QasmLogLevel::info;
    if(s=="debug") return QasmLogLevel::debug;
    if(s=="trace") return QasmLogLevel::trace;
    return std::nullopt;
}
std::string QasmSourceLocation::str() const {
    return file+":"+std::to_string(line)+":"+std::to_string(column);
}
QasmError::QasmError(QasmSourceLocation where, const std::string& message)
    : std::runtime_error(where.str()+": "+message), where_(std::move(where)) {}

std::string QasmProgram::qubit_name(std::size_t q) const {
    for(const auto& r:quantum) if(q>=r.offset && q<r.offset+r.size) return r.name+"["+std::to_string(q-r.offset)+"]";
    return "q?"+std::to_string(q);
}
std::string QasmProgram::clbit_name(std::size_t c) const {
    for(const auto& r:classical) if(c>=r.offset && c<r.offset+r.size) return r.name+"["+std::to_string(c-r.offset)+"]";
    return "c?"+std::to_string(c);
}
std::size_t QasmProgram::depth() const {
    std::vector<std::size_t> level(qubits,0);std::size_t best=0;
    for(const auto& g:gates) {
        std::size_t top=0;
        for(const auto& q:g.qubits) top=std::max(top,level[std::size_t(q)]);
        for(const auto& q:g.qubits) level[std::size_t(q)]=top+1;
        best=std::max(best,top+1);
    }
    return best;
}

namespace {
// ---------------------------------------------------------------- lexer
enum class Tok { identifier, integer, real, string, symbol, end };
struct Token {
    Tok kind; std::string text; std::size_t line, column;
};
std::vector<Token> lex(std::string_view src, const std::string& file) {
    std::vector<Token> out;std::size_t i=0,line=1,col=1;
    auto advance=[&](std::size_t n=1){for(std::size_t k=0;k<n && i<src.size();++k){if(src[i]=='\n'){++line;col=1;}else ++col;++i;}};
    auto here=[&]{return QasmSourceLocation{file,line,col};};
    while(i<src.size()) {
        const unsigned char c=src[i];
        if(std::isspace(c)) {advance();continue;}
        if(src.compare(i,2,"//")==0) {while(i<src.size() && src[i]!='\n')advance();continue;}
        if(src.compare(i,2,"/*")==0) {
            const auto start=here();advance(2);
            while(i<src.size() && src.compare(i,2,"*/")!=0)advance();
            if(i>=src.size())throw QasmError(start,"unterminated block comment");
            advance(2);continue;
        }
        Token t{Tok::symbol,"",line,col};
        // UTF-8 "π" (0xCF 0x80) and "τ" (0xCF 0x84) are QASM 3 constants.
        if(c==0xCF && i+1<src.size() && (static_cast<unsigned char>(src[i+1])==0x80 || static_cast<unsigned char>(src[i+1])==0x84)) {
            t.kind=Tok::identifier;t.text=static_cast<unsigned char>(src[i+1])==0x80?"pi":"tau";advance(2);out.push_back(t);continue;
        }
        if(std::isalpha(c) || c=='_' || c=='$') {
            t.kind=Tok::identifier;
            while(i<src.size() && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i]=='_' || src[i]=='$')) {t.text+=src[i];advance();}
            out.push_back(t);continue;
        }
        if(std::isdigit(c) || (c=='.' && i+1<src.size() && std::isdigit(static_cast<unsigned char>(src[i+1])))) {
            bool real=false;
            while(i<src.size() && std::isdigit(static_cast<unsigned char>(src[i]))) {t.text+=src[i];advance();}
            if(i<src.size() && src[i]=='.') {real=true;t.text+='.';advance();while(i<src.size() && std::isdigit(static_cast<unsigned char>(src[i]))) {t.text+=src[i];advance();}}
            if(i<src.size() && (src[i]=='e' || src[i]=='E')) {
                std::size_t j=i+1;if(j<src.size() && (src[j]=='+' || src[j]=='-'))++j;
                if(j<src.size() && std::isdigit(static_cast<unsigned char>(src[j]))) {
                    real=true;while(i<j){t.text+=src[i];advance();}
                    while(i<src.size() && std::isdigit(static_cast<unsigned char>(src[i]))) {t.text+=src[i];advance();}
                }
            }
            t.kind=real?Tok::real:Tok::integer;out.push_back(t);continue;
        }
        if(c=='"') {
            const auto start=here();advance();t.kind=Tok::string;
            while(i<src.size() && src[i]!='"' && src[i]!='\n') {t.text+=src[i];advance();}
            if(i>=src.size() || src[i]!='"')throw QasmError(start,"unterminated string literal");
            advance();out.push_back(t);continue;
        }
        static const char* pairs[]={"->","==","!=","<=",">=","**","&&","||","<<",">>"};
        bool matched=false;
        for(const char* p:pairs) if(src.compare(i,2,p)==0) {t.text=p;advance(2);matched=true;break;}
        if(!matched) {
            if(std::string_view("(){}[];,+-*/^=@:<>!~&|%").find(char(c))==std::string_view::npos)
                throw QasmError(here(),std::string("unexpected character '")+char(c)+"'");
            t.text=std::string(1,char(c));advance();
        }
        out.push_back(t);
    }
    out.push_back(Token{Tok::end,"<end of file>",line,col});
    return out;
}

// ---------------------------------------------------------------- expressions
// Parsed once (gate bodies are re-evaluated per call with bound parameters).
struct Expr {
    enum class Kind { number, constant, parameter, unary, binary, call } kind;
    Real value = 0; std::string name; char op = 0;
    std::vector<std::shared_ptr<const Expr>> args;
    QasmSourceLocation where;
};
using ExprPtr = std::shared_ptr<const Expr>;
// Retain exact rational and pi-linear expressions through macro expansion.
// Transcendental and higher-degree expressions keep their numerical lowering.
struct PiLinear { Rational constant,pi; };
using ExactBindings=std::map<std::string,PiLinear>;
std::optional<PiLinear> exact_angle(const Expr& expr,const ExactBindings& bound) {
    switch(expr.kind) {
    case Expr::Kind::number: {
        // The lexer has already validated the decimal spelling.
        const auto& spelling=expr.name;
        if(spelling.size()>128)return {};
        const auto scientific=spelling.find_first_of("eE");
        const auto mantissa=spelling.substr(0,scientific);
        int exponent=0;
        if(scientific!=std::string::npos) {
            const auto tail=spelling.substr(scientific+1);
            if(tail.size()>4)return {};
            exponent=std::stoi(tail);
        }
        bool fractional=false;
        Integer numerator=0;
        for(char c:mantissa) {
            if(c=='.') {fractional=true;continue;}
            numerator=numerator*10+(c-'0');
            if(fractional)--exponent;
        }
        if(exponent>256 || exponent<-256)return {};
        Integer power=1;
        for(int i=0;i<std::abs(exponent);++i)power*=10;
        return PiLinear{exponent>=0?Rational(numerator*power):Rational(numerator)/power,0};
    }
    case Expr::Kind::constant:
        if(expr.name=="pi")return PiLinear{0,1};
        if(expr.name=="tau")return PiLinear{0,2};
        return {};
    case Expr::Kind::parameter:
        if(auto found=bound.find(expr.name);found!=bound.end())return found->second;
        return {};
    case Expr::Kind::unary:
        if(auto value=exact_angle(*expr.args[0],bound))
            return expr.op=='-'?PiLinear{-value->constant,-value->pi}:*value;
        return {};
    case Expr::Kind::binary: {
        const auto a=exact_angle(*expr.args[0],bound),b=exact_angle(*expr.args[1],bound);
        if(!a || !b)return {};
        switch(expr.op) {
        case '+': return PiLinear{a->constant+b->constant,a->pi+b->pi};
        case '-': return PiLinear{a->constant-b->constant,a->pi-b->pi};
        case '*': if(a->pi==0 || b->pi==0)
            return PiLinear{a->constant*b->constant,a->constant*b->pi+a->pi*b->constant};
            return {};
        case '/': if(b->pi==0 && b->constant!=0)
            return PiLinear{a->constant/b->constant,a->pi/b->constant};
            return {};
        default: return {};
        }
    }
    case Expr::Kind::call: return {};
    }
    return {};
}
const Real& pi_value() {static const Real v=boost::math::constants::pi<Real>();return v;}
const Real& e_value() {static const Real v=boost::math::constants::e<Real>();return v;}
Real evaluate(const Expr& e, const std::map<std::string,Real>& bound) {
    using std::sin;using std::cos;using std::tan;using std::exp;using std::log;using std::sqrt;
    using std::asin;using std::acos;using std::atan;using std::pow;
    switch(e.kind) {
    case Expr::Kind::number: return e.value;
    case Expr::Kind::constant:
        if(e.name=="pi")return pi_value();
        if(e.name=="tau")return Real(2*pi_value());
        return e_value();
    case Expr::Kind::parameter: {
        auto it=bound.find(e.name);
        if(it==bound.end())throw QasmError(e.where,"unknown identifier '"+e.name+"' in expression");
        return it->second;
    }
    case Expr::Kind::unary: {const Real v=evaluate(*e.args[0],bound);return e.op=='-'?Real(-v):v;}
    case Expr::Kind::binary: {
        const Real a=evaluate(*e.args[0],bound),b=evaluate(*e.args[1],bound);
        switch(e.op) {
        case '+': return Real(a+b);
        case '-': return Real(a-b);
        case '*': return Real(a*b);
        case '/': if(b==0)throw QasmError(e.where,"division by zero");return Real(a/b);
        default: return Real(pow(a,b));
        }
    }
    case Expr::Kind::call: {
        const Real v=evaluate(*e.args[0],bound);
        if(e.name=="sin")return Real(sin(v));
        if(e.name=="cos")return Real(cos(v));
        if(e.name=="tan")return Real(tan(v));
        if(e.name=="exp")return Real(exp(v));
        if(e.name=="ln" || e.name=="log") {if(v<=0)throw QasmError(e.where,"ln of non-positive value");return Real(log(v));}
        if(e.name=="sqrt") {if(v<0)throw QasmError(e.where,"sqrt of negative value");return Real(sqrt(v));}
        if(e.name=="asin" || e.name=="arcsin")return Real(asin(v));
        if(e.name=="acos" || e.name=="arccos")return Real(acos(v));
        if(e.name=="atan" || e.name=="arctan")return Real(atan(v));
        throw QasmError(e.where,"unknown function '"+e.name+"'");
    }
    }
    throw QasmError(e.where,"invalid expression");
}
std::string format_real(const Real& v) {std::ostringstream s;s.precision(12);s<<v;return s.str();}

// ---------------------------------------------------------------- program model
struct Argument { std::string reg; std::optional<std::size_t> index; QasmSourceLocation where; };
struct BodyCall {
    std::string name; std::vector<ExprPtr> parameters; std::vector<std::string> arguments; QasmSourceLocation where;
};
struct GateDefinition {
    std::string name; std::vector<std::string> parameters, arguments; std::vector<BodyCall> body;
    bool opaque=false; QasmSourceLocation where;
};
struct NativeSignature {
    std::size_t qubits, parameters; bool variadic=false; // variadic: controls..., target
    bool accepts(std::size_t q) const {return variadic?q>=qubits:q==qubits;}
};
std::optional<NativeSignature> native_signature(const std::string& name) {
    if(name=="mcx" || name=="mcz")return NativeSignature{1,0,true};
    if(name=="mcp")return NativeSignature{1,1,true};
    if(name=="U")return NativeSignature{1,3};
    if(name=="CX")return NativeSignature{2,0};
    if(name=="gphase")return NativeSignature{0,1};
    if(name=="phase")return NativeSignature{1,1};
    if(name=="cphase")return NativeSignature{2,1};
    if(name=="csxdg")return NativeSignature{2,0};
    for(const auto& g:GateLibrary::catalog())
        if(g.name==name) return NativeSignature{std::size_t(g.qubits),std::size_t(g.parameters)};
    return std::nullopt;
}

class Parser {
public:
    Parser(const QasmFrontendOptions& options, QasmProgram& program)
        : options_(options), program_(program) {}

    void run_file(const std::filesystem::path& path) {
        std::ifstream in(path,std::ios::binary);
        if(!in)throw QasmError(QasmSourceLocation{path.string(),0,0},"cannot open file");
        std::ostringstream buffer;buffer<<in.rdbuf();
        run(buffer.str(),path.string(),path.parent_path());
    }
    void run(std::string_view src, const std::string& file, const std::filesystem::path& dir) {
        if(!active_files_.insert(file).second)
            throw QasmError(QasmSourceLocation{file,0,0},"recursive include");
        ++program_.statistics.files;
        program_.statistics.bytes+=src.size();
        program_.statistics.lines+=std::size_t(std::count(src.begin(),src.end(),'\n'))+(src.empty()||src.back()=='\n'?0:1);
        auto tokens=[&] {
            ProgressScope lexing("front.qasm.lex",0,true,file);
            return lex(src,file);
        }();
        program_.statistics.tokens+=tokens.size()-1;
        log(QasmLogLevel::debug,"lex "+file+": "+std::to_string(src.size())+" bytes, "+std::to_string(tokens.size()-1)+" tokens");
        auto saved_tokens=std::move(tokens_);auto saved_pos=pos_;auto saved_file=file_;auto saved_dir=dir_;
        tokens_=std::move(tokens);pos_=0;file_=file;dir_=dir;
        {
            ProgressScope lowering("front.qasm.lower_tokens",tokens_.size()-1,true,file);
            while(peek().kind!=Tok::end) {
                const auto before=pos_;
                statement();
                lowering.completed(pos_-before);
            }
        }
        tokens_=std::move(saved_tokens);pos_=saved_pos;file_=saved_file;dir_=saved_dir;
        active_files_.erase(file);
    }
    void finish() {
        if(program_.measurements.empty()) {
            program_.implicit_measurement=true;
            if(program_.classical.empty() || program_.clbits<program_.qubits) {
                program_.classical.push_back(QasmRegister{"meas",program_.clbits,program_.qubits});
                const auto offset=program_.clbits;program_.clbits+=program_.qubits;
                for(std::size_t q=0;q<program_.qubits;++q) program_.measurements.push_back({q,offset+q,{}});
            } else {
                for(std::size_t q=0;q<program_.qubits;++q) program_.measurements.push_back({q,q,{}});
            }
            log(QasmLogLevel::info,"no measure statement: measuring all "+std::to_string(program_.qubits)+" qubits at the end");
        }
        for(const auto& [name,def]:definitions_) if(!def.opaque && !used_macros_.contains(name))
            log(QasmLogLevel::debug,"gate definition '"+name+"' ("+def.where.str()+") is never used");
    }

private:
    const QasmFrontendOptions& options_;
    QasmProgram& program_;
    std::vector<Token> tokens_; std::size_t pos_=0;
    std::string file_; std::filesystem::path dir_;
    std::set<std::string> active_files_, used_macros_;
    std::map<std::string,GateDefinition> definitions_;
    std::map<std::string,QasmRegister> qregs_, cregs_;
    std::vector<std::optional<QasmSourceLocation>> measured_;  // per qubit
    std::vector<bool> touched_;
    std::vector<std::size_t> slot_;  // per qubit: next free gate time slot
    bool version_seen_=false;

    bool enabled(QasmLogLevel level) const {return options_.log && level<=options_.verbosity;}
    void log(QasmLogLevel level, const std::string& message) const {if(enabled(level))options_.log(level,message);}

    const Token& peek(std::size_t k=0) const {return tokens_[std::min(pos_+k,tokens_.size()-1)];}
    QasmSourceLocation where(const Token& t) const {return QasmSourceLocation{file_,t.line,t.column};}
    QasmSourceLocation where() const {return where(peek());}
    const Token& take() {const Token& t=tokens_[pos_];if(t.kind!=Tok::end)++pos_;return t;}
    bool accept(std::string_view text) {if(peek().kind==Tok::symbol && peek().text==text){take();return true;}return false;}
    void expect(std::string_view text) {
        if(!accept(text))throw QasmError(where(),"expected '"+std::string(text)+"' but found '"+peek().text+"'");
    }
    std::string identifier(const char* what) {
        if(peek().kind!=Tok::identifier)throw QasmError(where(),std::string("expected ")+what+" but found '"+peek().text+"'");
        return take().text;
    }
    std::size_t integer(const char* what) {
        if(peek().kind!=Tok::integer)throw QasmError(where(),std::string("expected integer ")+what+" but found '"+peek().text+"'");
        const auto t=take();
        try {return std::stoull(t.text);} catch(...) {throw QasmError(where(t),"integer out of range");}
    }

    // ---------------- statements
    void statement() {
        ++program_.statistics.statements;
        const Token& t=peek();
        if(enabled(QasmLogLevel::trace)) log(QasmLogLevel::trace,"statement at "+where(t).str()+" begins with '"+t.text+"'");
        if(t.kind!=Tok::identifier)throw QasmError(where(t),"expected a statement but found '"+t.text+"'");
        const std::string& k=t.text;
        if(k=="OPENQASM") return version();
        if(k=="include") return include();
        if(k=="qreg" || k=="creg") return register_qasm2(k=="qreg");
        if((k=="qubit" || k=="bit") && (peek(1).text=="[" || peek(1).kind==Tok::identifier)) return register_qasm3(k=="qubit");
        if(k=="gate") return gate_definition(false);
        if(k=="opaque") return gate_definition(true);
        if(k=="measure") return measure_qasm2();
        if(k=="barrier") return barrier();
        if(k=="reset") return reset();
        if(k=="if" || k=="while" || k=="for" || k=="def" || k=="defcal" || k=="cal" || k=="box" || k=="delay" || k=="input" || k=="output" || k=="const" || k=="let" || k=="switch")
            throw QasmError(where(t),"'"+k+"' (classical control / timing) is not supported: only static circuits with terminal measurement can be compiled");
        if(k=="ctrl" || k=="negctrl" || k=="inv" || k=="pow")
            throw QasmError(where(t),"gate modifier '"+k+" @' is not supported");
        if(peek(1).text=="=" || (peek(1).text=="[" && is_qasm3_assign_measure())) return measure_qasm3();
        return gate_statement();
    }
    bool is_qasm3_assign_measure() const {
        // c[0] = measure q[0];
        std::size_t k=1;while(peek(k).kind!=Tok::end && peek(k).text!=";" && peek(k).text!="=")++k;
        return peek(k).text=="=";
    }
    void version() {
        take();
        const auto t=take();
        if(t.kind!=Tok::integer && t.kind!=Tok::real)throw QasmError(where(t),"expected version number");
        expect(";");
        if(version_seen_)throw QasmError(where(t),"duplicate OPENQASM header");
        version_seen_=true;program_.version=t.text;
        if(!(t.text.starts_with("2") || t.text.starts_with("3")))
            log(QasmLogLevel::warn,"OPENQASM "+t.text+" is not a known version; parsing with the 2.0/3 static subset");
        log(QasmLogLevel::info,"OpenQASM version "+t.text);
    }
    void include() {
        const auto start=where();take();
        if(peek().kind!=Tok::string)throw QasmError(where(),"expected include file name string");
        const std::string name=take().text;expect(";");
        if(name=="qelib1.inc" || name=="stdgates.inc") {
            log(QasmLogLevel::debug,"include \""+name+"\": standard library is native (GateLibrary), not re-parsed");
            return;
        }
        std::vector<std::filesystem::path> candidates{dir_/name};
        for(const auto& p:options_.include_paths) candidates.push_back(p/name);
        for(const auto& path:candidates) {
            std::error_code ec;
            if(std::filesystem::is_regular_file(path,ec)) {
                log(QasmLogLevel::info,"include \""+name+"\" -> "+path.string());
                run_file(path);return;
            }
        }
        throw QasmError(start,"include file \""+name+"\" not found");
    }
    void declare(bool quantum, const std::string& name, std::size_t size, const QasmSourceLocation& at) {
        if(qregs_.contains(name) || cregs_.contains(name))throw QasmError(at,"register '"+name+"' already declared");
        if(size==0)throw QasmError(at,"register '"+name+"' has zero size");
        auto& total=quantum?program_.qubits:program_.clbits;
        QasmRegister r{name,total,size};total+=size;
        (quantum?program_.quantum:program_.classical).push_back(r);
        (quantum?qregs_:cregs_).emplace(name,r);
        if(quantum) {measured_.resize(program_.qubits);touched_.resize(program_.qubits,false);}
        log(QasmLogLevel::info,std::string(quantum?"qreg ":"creg ")+name+"["+std::to_string(size)+"] -> "
            +(quantum?"qubits ":"clbits ")+std::to_string(r.offset)+".."+std::to_string(r.offset+size-1));
    }
    void register_qasm2(bool quantum) {
        take();const auto at=where();const auto name=identifier("register name");
        expect("[");const auto size=integer("register size");expect("]");expect(";");
        declare(quantum,name,size,at);
    }
    void register_qasm3(bool quantum) {
        take();std::size_t size=1;
        if(accept("[")) {size=integer("register size");expect("]");}
        const auto at=where();const auto name=identifier("register name");
        if(accept("=")) throw QasmError(at,"initialized classical declarations are not supported");
        expect(";");declare(quantum,name,size,at);
    }
    std::vector<std::string> identifier_list(const char* what, std::string_view terminator) {
        std::vector<std::string> out;
        if(peek().text==terminator)return out;
        do out.push_back(identifier(what)); while(accept(","));
        return out;
    }
    void gate_definition(bool opaque) {
        const auto at=where();take();
        GateDefinition def;def.opaque=opaque;def.where=at;def.name=identifier("gate name");
        if(accept("(")) {def.parameters=identifier_list("parameter name",")");expect(")");}
        def.arguments=identifier_list("qubit argument","{");
        if(def.arguments.empty())throw QasmError(at,"gate '"+def.name+"' has no qubit arguments");
        {std::set<std::string> seen;for(const auto& a:def.arguments)if(!seen.insert(a).second)throw QasmError(at,"duplicate argument '"+a+"' in gate '"+def.name+"'");}
        if(opaque) {expect(";");++program_.statistics.opaque_definitions;}
        else {
            expect("{");
            const std::set<std::string> params(def.parameters.begin(),def.parameters.end()),args(def.arguments.begin(),def.arguments.end());
            while(!accept("}")) {
                if(peek().kind==Tok::end)throw QasmError(at,"unterminated body of gate '"+def.name+"'");
                const auto bat=where();
                const auto name=identifier("gate call in body");
                if(name=="barrier") {identifier_list("qubit argument",";");expect(";");continue;}
                if(name=="ctrl" || name=="negctrl" || name=="inv" || name=="pow")
                    throw QasmError(bat,"gate modifier '"+name+" @' is not supported");
                BodyCall call{name,{},{},bat};
                if(accept("(")) {
                    if(peek().text!=")") do call.parameters.push_back(expression(&params)); while(accept(","));
                    expect(")");
                }
                call.arguments=identifier_list("qubit argument",";");
                for(const auto& a:call.arguments) if(!args.contains(a))
                    throw QasmError(bat,"'"+a+"' is not an argument of gate '"+def.name+"'");
                expect(";");
                if(!native_signature(call.name) && !definitions_.contains(call.name))
                    throw QasmError(bat,"gate '"+call.name+"' used in '"+def.name+"' before it is defined");
                def.body.push_back(std::move(call));
            }
            ++program_.statistics.gate_definitions;
        }
        if(definitions_.contains(def.name))throw QasmError(at,"gate '"+def.name+"' already defined");
        const auto native=native_signature(def.name);
        if(native && options_.prefer_native && native->accepts(def.arguments.size()) && native->parameters==def.parameters.size())
            log(QasmLogLevel::debug,"gate '"+def.name+"' definition at "+at.str()+" matches native primitive; native lowering is used");
        else if(native)
            log(QasmLogLevel::warn,"gate '"+def.name+"' redefines a native primitive with a different signature; user definition is used");
        log(QasmLogLevel::debug,std::string(opaque?"opaque ":"gate ")+def.name+"("+std::to_string(def.parameters.size())+" params) on "
            +std::to_string(def.arguments.size())+" qubits, body "+std::to_string(def.body.size())+" calls");
        definitions_.emplace(def.name,std::move(def));
    }

    // ---------------- expressions (precedence climbing)
    ExprPtr make(Expr e) {return std::make_shared<const Expr>(std::move(e));}
    ExprPtr expression(const std::set<std::string>* params) {return additive(params);}
    ExprPtr additive(const std::set<std::string>* p) {
        auto left=multiplicative(p);
        while(peek().kind==Tok::symbol && (peek().text=="+" || peek().text=="-")) {
            const auto at=where();const char op=take().text[0];
            left=make(Expr{Expr::Kind::binary,0,"",op,{left,multiplicative(p)},at});
        }
        return left;
    }
    ExprPtr multiplicative(const std::set<std::string>* p) {
        auto left=unary(p);
        while(peek().kind==Tok::symbol && (peek().text=="*" || peek().text=="/")) {
            const auto at=where();const char op=take().text[0];
            left=make(Expr{Expr::Kind::binary,0,"",op,{left,unary(p)},at});
        }
        return left;
    }
    ExprPtr unary(const std::set<std::string>* p) {
        if(peek().kind==Tok::symbol && (peek().text=="-" || peek().text=="+")) {
            const auto at=where();const char op=take().text[0];
            return make(Expr{Expr::Kind::unary,0,"",op,{unary(p)},at});
        }
        return power(p);
    }
    ExprPtr power(const std::set<std::string>* p) {
        auto base=primary(p);
        if(peek().kind==Tok::symbol && (peek().text=="^" || peek().text=="**")) {
            const auto at=where();take();
            return make(Expr{Expr::Kind::binary,0,"",'^',{base,unary(p)},at}); // right associative
        }
        return base;
    }
    ExprPtr primary(const std::set<std::string>* p) {
        const auto at=where();const Token t=take();
        if(t.kind==Tok::integer || t.kind==Tok::real) {
            std::string text=t.text;if(text.starts_with("."))text="0"+text;if(text.ends_with("."))text+="0";
            return make(Expr{Expr::Kind::number,Number::decimal(text).real(),text,0,{},at});
        }
        if(t.kind==Tok::symbol && t.text=="(") {auto e=expression(p);expect(")");return e;}
        if(t.kind==Tok::identifier) {
            if(t.text=="pi" || t.text=="tau" || t.text=="euler")
                return make(Expr{Expr::Kind::constant,0,t.text,0,{},at});
            if(peek().text=="(") {
                take();auto arg=expression(p);expect(")");
                return make(Expr{Expr::Kind::call,0,t.text,0,{arg},at});
            }
            if(!p || !p->contains(t.text))throw QasmError(at,"unknown identifier '"+t.text+"' in expression");
            return make(Expr{Expr::Kind::parameter,0,t.text,0,{},at});
        }
        throw QasmError(at,"expected expression but found '"+t.text+"'");
    }

    // ---------------- operands
    Argument argument() {
        Argument a;a.where=where();a.reg=identifier("register");
        if(accept("[")) {a.index=integer("index");expect("]");}
        return a;
    }
    std::vector<std::size_t> resolve(const Argument& a, bool quantum) {
        const auto& table=quantum?qregs_:cregs_;
        auto it=table.find(a.reg);
        if(it==table.end())throw QasmError(a.where,std::string("unknown ")+(quantum?"quantum":"classical")+" register '"+a.reg+"'");
        const auto& r=it->second;
        if(a.index) {
            if(*a.index>=r.size)throw QasmError(a.where,"index "+std::to_string(*a.index)+" out of range for "+a.reg+"["+std::to_string(r.size)+"]");
            return {r.offset+*a.index};
        }
        std::vector<std::size_t> all(r.size);for(std::size_t i=0;i<r.size;++i)all[i]=r.offset+i;return all;
    }
    // QASM broadcast rule: whole-register operands must agree in size.
    std::vector<std::vector<std::size_t>> broadcast(const std::vector<Argument>& args, bool quantum, const QasmSourceLocation& at) {
        std::vector<std::vector<std::size_t>> resolved;std::size_t width=1;
        for(const auto& a:args) {
            resolved.push_back(resolve(a,quantum));
            if(!a.index) {
                if(width!=1 && resolved.back().size()!=width)throw QasmError(a.where,"broadcast register sizes differ");
                width=resolved.back().size();
            }
        }
        std::vector<std::vector<std::size_t>> rows(width);
        for(std::size_t i=0;i<width;++i) for(std::size_t k=0;k<args.size();++k)
            rows[i].push_back(args[k].index?resolved[k][0]:resolved[k][i]);
        if(width>1)log(QasmLogLevel::trace,"broadcast at "+at.str()+" over "+std::to_string(width)+" register positions");
        return rows;
    }

    // ---------------- executable statements
    void gate_statement() {
        const auto at=where();const auto name=identifier("gate name");
        std::vector<ExprPtr> params;
        if(accept("(")) {
            if(peek().text!=")") do params.push_back(expression(nullptr)); while(accept(","));
            expect(")");
        }
        std::vector<Argument> args;
        if(peek().text!=";") do args.push_back(argument()); while(accept(","));
        expect(";");
        std::vector<Real> values;for(const auto& e:params)values.push_back(evaluate(*e,{}));
        std::vector<std::optional<PiLinear>> exact;
        for(const auto& e:params)exact.push_back(exact_angle(*e,{}));
        for(const auto& row:broadcast(args,true,at)) {
            {std::set<std::size_t> distinct(row.begin(),row.end());
             if(distinct.size()!=row.size())throw QasmError(at,"gate '"+name+"' applied to the same qubit twice");}
            ++program_.statistics.top_level_calls;
            schedule(row);
            apply(name,values,row,at,"",0,exact);
        }
    }
    void schedule(const std::vector<std::size_t>& qubits) {
        auto& st=program_.statistics;
        if(slot_.size()<program_.qubits)slot_.resize(program_.qubits,0);
        std::size_t t=0;for(auto q:qubits)t=std::max(t,slot_[q]);
        for(auto q:qubits)slot_[q]=t+1;
        if(st.layer_widths.size()<=t)st.layer_widths.resize(t+1,0);
        ++st.layer_widths[t];st.gate_layers=st.layer_widths.size();
    }
    void apply(const std::string& name, const std::vector<Real>& values, const std::vector<std::size_t>& qubits,
               const QasmSourceLocation& at, const std::string& origin, std::size_t depth,
               const std::vector<std::optional<PiLinear>>& exact) {
        program_.statistics.max_expansion_depth=std::max(program_.statistics.max_expansion_depth,depth);
        if(depth>options_.max_expansion_depth)throw QasmError(at,"gate expansion deeper than "+std::to_string(options_.max_expansion_depth));
        auto def=definitions_.find(name);
        const auto native=native_signature(name);
        const bool use_native=native && (def==definitions_.end() || (options_.prefer_native
            && native->accepts(def->second.arguments.size()) && native->parameters==def->second.parameters.size()));
        if(use_native) {
            if(!native->accepts(qubits.size()) || values.size()!=native->parameters)
                throw QasmError(at,"gate '"+name+"' expects "+std::to_string(native->parameters)+" parameters and "
                    +(native->variadic?"at least ":"")+std::to_string(native->qubits)+" qubits, got "+std::to_string(values.size())+" and "+std::to_string(qubits.size()));
            for(auto q:qubits) {
                if(measured_[q])throw QasmError(at,"gate '"+name+"' acts on "+program_.qubit_name(q)+" after its measurement at "
                    +measured_[q]->str()+": mid-circuit measurement is not supported");
                touched_[q]=true;
            }
            if(options_.drop_identity && (name=="id" || name=="u0" || name=="i")) {
                ++program_.statistics.identities_dropped;
                log(QasmLogLevel::trace,"drop identity '"+name+"' at "+at.str());
                return;
            }
            QasmGateCall call{name,{},values,at,origin,{}};
            if(exact.size()==1 && exact[0] && exact[0]->constant==0)call.pi_parameter=exact[0]->pi;
            for(auto q:qubits)call.qubits.emplace_back(q);
            ++program_.statistics.native_histogram[name];
            if(enabled(QasmLogLevel::trace)) {
                std::string s="lower "+(origin.empty()?std::string():origin+">")+name;
                if(!values.empty()) {s+="(";for(std::size_t i=0;i<values.size();++i)s+=(i?",":"")+format_real(values[i]);s+=")";}
                for(std::size_t i=0;i<qubits.size();++i)s+=(i?", ":" ")+program_.qubit_name(qubits[i]);
                log(QasmLogLevel::trace,s+"  @"+at.str());
            }
            program_.gates.push_back(std::move(call));
            return;
        }
        if(def==definitions_.end())throw QasmError(at,"unknown gate '"+name+"'");
        const auto& d=def->second;
        if(d.opaque)throw QasmError(at,"opaque gate '"+name+"' has no definition and cannot be simulated");
        if(qubits.size()!=d.arguments.size() || values.size()!=d.parameters.size())
            throw QasmError(at,"gate '"+name+"' expects "+std::to_string(d.parameters.size())+" parameters and "
                +std::to_string(d.arguments.size())+" qubits, got "+std::to_string(values.size())+" and "+std::to_string(qubits.size()));
        used_macros_.insert(name);
        ++program_.statistics.macro_expansions;++program_.statistics.macro_histogram[name];
        std::map<std::string,Real> bound;for(std::size_t i=0;i<values.size();++i)bound[d.parameters[i]]=values[i];
        ExactBindings exact_bound;
        for(std::size_t i=0;i<exact.size();++i)if(exact[i])exact_bound.emplace(d.parameters[i],*exact[i]);
        std::map<std::string,std::size_t> wires;for(std::size_t i=0;i<qubits.size();++i)wires[d.arguments[i]]=qubits[i];
        if(enabled(QasmLogLevel::trace)) {
            std::string s="expand "+name;for(const auto& [k,v]:bound)s+=" "+k+"="+format_real(v);
            for(const auto& [k,v]:wires)s+=" "+k+"="+program_.qubit_name(v);
            log(QasmLogLevel::trace,s+" ("+std::to_string(d.body.size())+" body calls, depth "+std::to_string(depth+1)+")");
        }
        const std::string chain=origin.empty()?name:origin+">"+name;
        for(const auto& call:d.body) {
            std::vector<Real> inner;for(const auto& e:call.parameters)inner.push_back(evaluate(*e,bound));
            std::vector<std::size_t> inner_q;for(const auto& a:call.arguments)inner_q.push_back(wires.at(a));
            std::vector<std::optional<PiLinear>> inner_exact;
            for(const auto& e:call.parameters)inner_exact.push_back(exact_angle(*e,exact_bound));
            apply(call.name,inner,inner_q,at,chain,depth+1,inner_exact);
        }
    }
    void record_measure(const Argument& qa, const Argument& ca, const QasmSourceLocation& at) {
        auto qs=resolve(qa,true);auto cs=resolve(ca,false);
        if(qs.size()!=cs.size())throw QasmError(at,"measure operand sizes differ ("+std::to_string(qs.size())+" qubits, "+std::to_string(cs.size())+" bits)");
        for(std::size_t i=0;i<qs.size();++i) {
            if(measured_[qs[i]])throw QasmError(at,program_.qubit_name(qs[i])+" measured twice (first at "+measured_[qs[i]]->str()+")");
            for(const auto& m:program_.measurements) if(m.clbit==cs[i])
                log(QasmLogLevel::warn,program_.clbit_name(cs[i])+" written by two measurements; the later one ("+at.str()+") wins");
            std::erase_if(program_.measurements,[&](const auto& m){return m.clbit==cs[i];});
            measured_[qs[i]]=at;
            program_.measurements.push_back({qs[i],cs[i],at});
            log(QasmLogLevel::debug,"measure "+program_.qubit_name(qs[i])+" -> "+program_.clbit_name(cs[i])+"  @"+at.str());
        }
    }
    void measure_qasm2() {
        const auto at=where();take();const auto qa=argument();expect("->");const auto ca=argument();expect(";");
        record_measure(qa,ca,at);
    }
    void measure_qasm3() {
        const auto at=where();const auto ca=argument();expect("=");
        if(identifier("'measure'")!="measure")throw QasmError(at,"only 'bit = measure qubit;' assignments are supported");
        const auto qa=argument();expect(";");
        record_measure(qa,ca,at);
    }
    void barrier() {
        const auto at=where();take();
        std::vector<Argument> args;if(peek().text!=";") do args.push_back(argument()); while(accept(","));
        expect(";");
        for(const auto& a:args)(void)resolve(a,true);
        ++program_.statistics.barriers;
        log(QasmLogLevel::trace,"barrier at "+at.str()+" (scheduling hint only; no semantic effect)");
    }
    void reset() {
        const auto at=where();take();const auto a=argument();expect(";");
        for(auto q:resolve(a,true)) {
            if(touched_[q] || measured_[q])
                throw QasmError(at,"reset of "+program_.qubit_name(q)+" after it was used is not supported (non-unitary mid-circuit operation)");
            ++program_.statistics.resets_elided;
            log(QasmLogLevel::debug,"reset "+program_.qubit_name(q)+" elided: qubit is still in |0>");
        }
    }
};
} // namespace

QasmFrontend::QasmFrontend(QasmFrontendOptions options) : options_(std::move(options)) {}
QasmProgram QasmFrontend::parse(std::string_view source, std::string file) const {
    QasmProgram program;Parser parser(options_,program);
    parser.run(source,file,std::filesystem::current_path());parser.finish();
    if(program.qubits==0)throw QasmError(QasmSourceLocation{file,0,0},"program declares no qubits");
    return program;
}
QasmProgram QasmFrontend::parse_file(const std::filesystem::path& path) const {
    QasmProgram program;Parser parser(options_,program);
    parser.run_file(path);parser.finish();
    if(program.qubits==0)throw QasmError(QasmSourceLocation{path.string(),0,0},"program declares no qubits");
    return program;
}
} // namespace carrier
