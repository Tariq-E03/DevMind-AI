public class DiscountService
{
    public decimal Calculate(
        decimal price,
        string? customerType)
    {
        decimal discountRate = customerType switch
        {
            "Regular" => 0.05m,
            "Premium" => 0.10m,
            "VIP" => 0.20m,
            _ => 0m
        };

        return price - (price * discountRate);
    }
}
