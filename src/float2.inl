__host__ __device__
constexpr float2 operator+(float2 lhs, float2 rhs) {
    lhs.x += rhs.x;
    lhs.y += rhs.y;
    return lhs;
}

__host__ __device__
constexpr float2 operator-(float2 lhs, float2 rhs) {
    lhs.x -= rhs.x;
    lhs.y -= rhs.y;
    return lhs;
}

__host__ __device__
constexpr float2 operator-(float2 vector) {
    vector.x = -vector.x;
    vector.y = -vector.y;
    return vector;
}

__host__ __device__
constexpr float2 operator*(float scalar, float2 vector) {
    vector.x *= scalar;
    vector.y *= scalar;
    return vector;
}

__host__ __device__
constexpr float2 operator*(float2 vector, float scalar) {
    return scalar * vector;
}

__host__ __device__
constexpr float2 operator/(float2 vector, float scalar) {
    vector.x /= scalar;
    vector.y /= scalar;
    return vector;
}