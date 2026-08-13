// 让 cargo 感知 templates/ 变更(askama 编译期内联模板, 不追踪则改模板不重编)
fn main() {
    println!("cargo:rerun-if-changed=templates");
    println!("cargo:rerun-if-changed=migrations");
}
