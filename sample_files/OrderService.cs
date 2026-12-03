public class OrderService
{
    public decimal CalculateTotal(Order order)
    {
        decimal total = 0;

        foreach (var item in order.Items)
        {
            total += item.Price * item.Quantity;
        }

        return total;
    }

    public void SaveOrder(Order order)
    {
        try
        {
            var database = new OrderRepository();
            database.Save(order);
        }
        catch (Exception)
        {
        }
    }
}
